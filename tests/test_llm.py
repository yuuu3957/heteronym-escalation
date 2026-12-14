"""LLM tests use a fake provider: no network, no cost."""

import json

import pytest

from src.llm import s2_full
from src.llm.client import BudgetExceeded, CachedLLM, CacheMiss
from src.run_llm import run_s2


class FakeProvider:
    model = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        return self.replies.pop(0), {"input_tokens": 10, "output_tokens": 5, "model_version": "fake"}


def test_cache_avoids_second_call(tmp_path):
    p = FakeProvider(['{"tokens": []}'])
    llm = CachedLLM("t", provider=p, live=True, cache_dir=tmp_path)
    llm.ask("sys", "u")
    llm.ask("sys", "u")
    assert p.calls == 1
    # a new instance reads the cache from disk without calling the provider
    llm2 = CachedLLM("t", provider=FakeProvider([]), live=False, cache_dir=tmp_path)
    assert llm2.ask("sys", "u")["text"] == '{"tokens": []}'


def test_not_live_raises_on_cache_miss(tmp_path):
    llm = CachedLLM("t", provider=FakeProvider([]), live=False, cache_dir=tmp_path)
    with pytest.raises(CacheMiss):
        llm.ask("sys", "u")


def test_budget(tmp_path):
    llm = CachedLLM("t", provider=FakeProvider(["{}", "{}"]), live=True, max_calls=1, cache_dir=tmp_path)
    llm.ask("s", "a")
    with pytest.raises(BudgetExceeded):
        llm.ask("s", "b")


def test_s2_parse():
    assert s2_full.parse('{"tokens": [["人気", "ひとけ"], ["が", "が"]]}') == [("人気", "ひとけ"), ("が", "が")]
    assert s2_full.parse("not json") is None
    assert s2_full.parse('{"tokens": [["a"]]}') is None


def test_run_s2_scores_target_span(tmp_path):
    item = {"id": "A1", "word": "人気", "text": "夜の公園は人気がない", "start": 5, "end": 7, "gold_kana": "ひとけ",
            "gold": "ひとけ", "is_majority": False}
    reply = json.dumps({"tokens": [["夜", "よる"], ["の", "の"], ["公園", "こうえん"], ["は", "は"],
                                   ["人気", "ひとけ"], ["が", "が"], ["ない", "ない"]]}, ensure_ascii=False)
    llm = CachedLLM("t", provider=FakeProvider([reply]), live=True, cache_dir=tmp_path)
    (rec,) = list(run_s2([item], llm))
    assert (rec["pred"], rec["correct"], rec["status"]) == ("ひとけ", True, "ok")
    assert rec["gold"] == "ひとけ" and rec["tokens"][4] == ["人気", "ひとけ"]
    assert rec["usage"]["input_tokens"] == 10


def test_run_s2_marks_not_run_without_cache(tmp_path):
    item = {"id": "A1", "word": "今日", "text": "今日", "start": 0, "end": 2, "gold": "きょー", "gold_kana": "きょう", "is_majority": True}
    llm = CachedLLM("t", provider=FakeProvider([]), live=False, cache_dir=tmp_path)
    (rec,) = list(run_s2([item], llm))
    assert rec["status"] == "not_run"


# ---- S3 -------------------------------------------------------------------
from src.llm import s3_select
from src.run_llm import run_s3

HITOKE = {"id": "A2", "word": "人気", "text": "夜の公園は人気がない", "start": 5, "end": 7,
          "gold": "ひとけ", "gold_kana": "ひとけ", "is_majority": False}


def test_s3_prompt_marks_target_and_lists_candidates():
    order = s3_select.candidate_order("人気", "A2")
    p = s3_select.user_prompt(HITOKE["text"], 5, 7, order)
    assert "【人気】" in p and "ひとけ" in p and "にんき" in p
    assert "Candidate" not in s3_select.user_prompt(HITOKE["text"], 5, 7, None)


def test_candidate_order_is_deterministic_and_item_specific():
    a = s3_select.candidate_order("上手", "A1")
    assert a == s3_select.candidate_order("上手", "A1")
    assert sorted(a) == sorted(s3_select.candidates("上手"))
    assert any(s3_select.candidate_order("上手", f"A{i}") != a for i in range(2, 10))


def test_s3_uses_llm_answer_when_valid(tmp_path):
    llm = CachedLLM("t", provider=FakeProvider(['{"reading": "ひとけ"}']), live=True, cache_dir=tmp_path)
    (rec,) = list(run_s3([HITOKE], llm))
    assert rec["triggered"] and rec["status"] == "ok" and rec["correct"]
    assert rec["sudachi_reading"] == "にんき"


def test_s3_falls_back_to_sudachi_on_invalid_answer(tmp_path):
    llm = CachedLLM("t", provider=FakeProvider(['{"reading": "ひとき"}']), live=True, cache_dir=tmp_path)
    (rec,) = list(run_s3([HITOKE], llm))
    assert rec["status"] == "invalid_answer" and rec["pred_raw"] == "にんき"


def test_s3_free_accepts_any_reading(tmp_path):
    llm = CachedLLM("t", provider=FakeProvider(['{"reading": "ヒトケ"}']), live=True, cache_dir=tmp_path)
    (rec,) = list(run_s3([HITOKE], llm, with_candidates=False))
    assert rec["status"] == "ok" and rec["pred_raw"] == "ひとけ"
