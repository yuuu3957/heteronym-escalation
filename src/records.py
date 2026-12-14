"""One self-contained prediction record per Set A item.

Every record carries the question, the gold answer, the prediction and the
method's raw output, so results can be inspected and re-analysed without
re-running any method.

Fields
  gold      correct reading from the corpus (braille-derived), canonical form
  pred      the method's reading in the same canonical form (compared with gold)
  pred_raw  the method's reading as it was output, in standard hiragana
            (e.g. きょう); canonical forms write long vowels as ー (きょー)
  correct   pred == gold
"""

from __future__ import annotations

from src.normalize import canonical, to_hiragana


def make_record(item: dict, reading: str | None, status: str, tokens=None, **extra) -> dict:
    pred = canonical(reading) if reading else None
    rec = {
        "id": item["id"],
        "word": item["word"],
        "text": item["text"],
        "start": item["start"],
        "end": item["end"],
        "gold": item["gold"],
        "is_majority": item["is_majority"],
        "pred": pred,
        "pred_raw": to_hiragana(reading) if reading else None,
        "correct": pred == item["gold"],
        "status": status,
    }
    if tokens is not None:
        rec["tokens"] = [list(t) for t in tokens]
    rec.update(extra)
    return rec
