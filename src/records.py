"""One self-contained prediction record per Set A item.

Every record carries the question, the gold answer, the prediction and the
method's raw output, so results can be inspected and re-analysed without
re-running any method.

Fields
  gold_kana  correct reading in standard kana spelling (e.g. きょう)
  pred_raw   the method's reading exactly as output, in hiragana
  correct    pred_raw == gold_kana   (strict: right reading AND right spelling;
             the primary metric, since furigana is shown to readers)
  gold       correct reading in canonical form (long vowels as ー: きょー)
  pred       the method's reading in canonical form
  correct_lenient  pred == gold   (right reading, spelling of long vowels ignored)
"""

from __future__ import annotations

from src.normalize import canonical, to_hiragana


def make_record(item: dict, reading: str | None, status: str, tokens=None, **extra) -> dict:
    pred = canonical(reading) if reading else None
    raw = to_hiragana(reading) if reading else None
    rec = {
        "id": item["id"],
        "word": item["word"],
        "text": item["text"],
        "start": item["start"],
        "end": item["end"],
        "gold_kana": item["gold_kana"],
        "is_majority": item["is_majority"],
        "pred_raw": raw,
        "correct": raw == item["gold_kana"],
        "gold": item["gold"],
        "pred": pred,
        "correct_lenient": pred == item["gold"],
        "status": status,
    }
    if tokens is not None:
        rec["tokens"] = [list(t) for t in tokens]
    rec.update(extra)
    return rec
