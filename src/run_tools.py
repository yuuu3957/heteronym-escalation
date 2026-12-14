"""Run the rule-based baselines (S0, S1) on Set A.

Output: results/predictions/<method>.jsonl, one self-contained record per item
(see src/records.py): question, gold, prediction, correct, status
("ok" | "align_fail") and the tool's raw (surface, reading) tokens.
"""

import json
from pathlib import Path

from src.align import kanji_pieces, span_reading
from src.methods.tools import METHODS
from src.records import make_record

OUT = Path("results/predictions")


def load_set_a():
    with Path("data/processed/set_a.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run(name, tokenize, items):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            toks = tokenize(it["text"])
            r = span_reading(kanji_pieces(it["text"], toks), it["start"], it["end"])
            rec = make_record(it, r, "ok" if r else "align_fail", tokens=toks)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    items = load_set_a()
    for name, tok in METHODS.items():
        run(name, tok, items)
        print("done", name)


if __name__ == "__main__":
    main()
