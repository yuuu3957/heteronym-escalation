"""S3: selective escalation.

1. Tokenise with Sudachi (S0) and split each token into kanji pieces
   (src.align.kanji_pieces), so 上手い yields the piece 上手.
2. A piece TRIGGERS when its text is in the heteronym inventory
   (data/processed/heteronyms.json, built from the dev split only).
3. For a triggered piece the LLM gets the sentence with the word marked 【】 and
   the word's candidate readings, and returns one reading.  An answer outside the
   candidates is rejected and the Sudachi reading is kept.
4. Every other piece keeps its Sudachi reading at zero cost.

S3-free is the same pipeline without the candidate list (ablation).

Candidates are the Sudachi dictionary readings of the word, proper-noun entries
excluded, in standard hiragana spelling.  They are shown in a per-item shuffled
order (seeded by the item id) because LLMs tend to prefer the first option: in
a 10-item pilot with alphabetical order, the first candidate (きょう) was chosen
for all five こんにち items.  The shown order is stored with each prediction so
position effects can be analysed.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from src.normalize import to_hiragana

SYSTEM_SELECT = """You choose how a Japanese word is read in context.
The target word is marked with 【 】 in the sentence. Choose the reading it has in THIS sentence from the candidate readings.
Return JSON only: {"reading": "<one candidate, copied exactly>"}."""

SYSTEM_FREE = """You determine how a Japanese word is read in context.
The target word is marked with 【 】 in the sentence. Give the reading it has in THIS sentence, in hiragana with standard kana spelling.
Return JSON only: {"reading": "<hiragana>"}."""


@lru_cache(maxsize=1)
def inventory() -> frozenset[str]:
    inv = json.loads(Path("data/processed/heteronyms.json").read_text(encoding="utf-8"))
    return frozenset(inv)


@lru_cache(maxsize=None)
def candidates(word: str) -> tuple[str, ...]:
    forms = {
        to_hiragana(m.reading_form())
        for m in _dic().lookup(word)
        if m.part_of_speech()[1] != "固有名詞"
    }
    return tuple(sorted(forms))


@lru_cache(maxsize=1)
def _dic():
    from sudachipy import Dictionary

    return Dictionary()


def candidate_order(word: str, item_id: str) -> list[str]:
    """Candidates in a deterministic, item-specific random order (seed 42)."""
    order = list(candidates(word))
    random.Random(f"42:{item_id}").shuffle(order)
    return order


def triggers(text: str, pieces) -> list[tuple[int, int]]:
    """Spans of kanji pieces whose text is in the inventory."""
    inv = inventory()
    return [(s, e) for s, e, r in pieces if text[s:e] in inv]


def mark(text: str, start: int, end: int) -> str:
    return text[:start] + "【" + text[start:end] + "】" + text[end:]


def user_prompt(text: str, start: int, end: int, order: list[str] | None = None) -> str:
    """Prompt for one target word; `order` lists the candidates to show (None = S3-free)."""
    msg = f"Sentence: {mark(text, start, end)}\nTarget word: {text[start:end]}"
    if order is not None:
        msg += "\nCandidate readings: " + ", ".join(order)
    return msg


def parse(raw: str) -> str | None:
    try:
        r = json.loads(raw)["reading"]
        return r.strip() if isinstance(r, str) and r.strip() else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
