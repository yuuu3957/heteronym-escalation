"""Build the heteronym inventory from the DEV split only.

A multi-kanji surface w (>= 2 characters) is a heteronym if, after merging
readings that are only phonological variants, it has at least two readings
that
  (a) are both listed for w in the Sudachi dictionary (filters alignment noise),
  (b) each occur >= MIN_COUNT times in dev, and
  (c) the second most frequent reading has share >= MIN_SHARE.
Readings are merged when they differ only by
  * rendaku (voicing of the first mora: こや / ごや), or
  * gemination / small-tsu (がてん / がってん).
Proper-noun-only readings (Sudachi POS 固有名詞) are dropped.

Output: data/processed/heteronyms.json
  {surface: {"readings": {canon: dev_count, ...}, "majority": canon,
             "candidates": [canonical readings listed in Sudachi]}}
"""

import json
from pathlib import Path

from sudachipy import Dictionary

from src.normalize import canonical

MIN_COUNT = 5
MIN_SHARE = 0.05

_VOICED = str.maketrans(
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ",
    "かきくけこさしすせそたちつてとはひふへほはひふへほ",
)


def variant_key(r: str) -> str:
    """Key under which phonological variants collapse."""
    r = r.replace("っ", "")
    return r[:1].translate(_VOICED) + r[1:] if r else r


def build(counts: dict, dic: Dictionary) -> dict:
    out = {}
    for w, cnt in counts.items():
        if len(w) < 2:
            continue
        entries = dic.lookup(w)
        common = {}
        for m in entries:
            if m.part_of_speech()[1] == "固有名詞":
                continue
            common.setdefault(variant_key(canonical(m.reading_form())), canonical(m.reading_form()))
        if len(common) < 2:
            continue
        merged: dict[str, int] = {}
        for r, n in cnt.items():
            k = variant_key(r)
            if k in common:
                merged[common[k]] = merged.get(common[k], 0) + n
        ranked = sorted(merged.items(), key=lambda x: -x[1])
        if len(ranked) < 2 or ranked[1][1] < MIN_COUNT:
            continue
        total = sum(merged.values())
        if ranked[1][1] / total < MIN_SHARE:
            continue
        readings = {r: n for r, n in ranked if n >= MIN_COUNT}
        out[w] = {
            "readings": readings,
            "majority": ranked[0][0],
            "candidates": sorted(set(common.values())),
            "dev_total": total,
        }
    return out


def main():
    counts = json.loads(Path("data/interim/dev_reading_counts.json").read_text(encoding="utf-8"))
    inv = build(counts, Dictionary())
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/processed/heteronyms.json").write_text(
        json.dumps(dict(sorted(inv.items(), key=lambda kv: -kv[1]["dev_total"])), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("heteronyms:", len(inv))


if __name__ == "__main__":
    main()
