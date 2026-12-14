"""Run the rule-based baselines (S0, S1) on Set A.

Output: results/predictions/<method>.jsonl with one line per item:
  {"id", "pred" (canonical reading or null), "status": "ok" | "align_fail"}
"""

import json
from pathlib import Path

from src.align import kanji_pieces, span_reading
from src.methods.tools import METHODS
from src.normalize import canonical

OUT = Path("results/predictions")


def load_set_a():
    with Path("data/processed/set_a.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run(name, tokenize, items):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            pieces = kanji_pieces(it["text"], tokenize(it["text"]))
            r = span_reading(pieces, it["start"], it["end"])
            rec = {"id": it["id"], "pred": canonical(r) if r else None, "status": "ok" if r else "align_fail"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    items = load_set_a()
    for name, tok in METHODS.items():
        run(name, tok, items)
        print("done", name)


if __name__ == "__main__":
    main()
