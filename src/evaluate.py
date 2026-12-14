"""Score predictions on Set A.

Metrics (all with 95% bootstrap CIs, 10,000 resamples, seed 42).  The bootstrap
resamples WORDS (cluster bootstrap): a tool tends to be right or wrong on every
sentence of the same word and reading, so resampling sentences would understate
uncertainty.  The CI therefore answers "how much would this change with a
different set of heteronyms?"

  acc_items      accuracy over all Set A items (stratified sample)
  acc_majority   accuracy on items whose gold is the word's most frequent reading in dev
  acc_minority   accuracy on all other items
  acc_min_A      minority items whose reading is context-determinable (type A,
                 see src/reading_types.py and data/processed/reading_types.csv)
  acc_min_B      minority items whose reading shares a meaning with the majority
                 reading (type B)
  acc_natural    per-word accuracy re-weighted by dev reading frequencies, then
                 averaged over words: an estimate of accuracy on running text
  align_fail     share of items where the method produced no reading for the span

Correctness is STRICT by default: the output must equal the gold reading in
standard kana spelling (gold_kana).  A second table uses the LENIENT criterion
(same reading after normalising long vowels); the gap between the two counts
items with the right reading but a wrong spelling.

Usage: python -m src.evaluate [method ...]    (default: every file in results/predictions)
Writes results/metrics.json and prints a Markdown table.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 42
N_BOOT = 10_000
PRED_DIR = Path("results/predictions")


def load_items():
    with Path("data/processed/set_a.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_types():
    import csv

    with Path("data/processed/reading_types.csv").open(encoding="utf-8") as f:
        return {(r["word"], r["minority_reading"]): r["type"] for r in csv.DictReader(f)}


def load_preds(method):
    with (PRED_DIR / f"{method}.jsonl").open(encoding="utf-8") as f:
        return {d["id"]: d for d in map(json.loads, f)}


def _weights(items, inv):
    """Dev frequency share of each (word, reading) cell among readings present in Set A."""
    present = defaultdict(set)
    for it in items:
        present[it["word"]].add(it["gold"])
    w = {}
    for word, rs in present.items():
        tot = sum(inv[word]["readings"][r] for r in rs)
        for r in rs:
            w[(word, r)] = inv[word]["readings"][r] / tot
    return w


def word_stats(correct, fail, items, cell_w, types):
    """Per-word sufficient statistics: counts for item-level metrics + natural accuracy."""
    stats = {}
    cell_acc = defaultdict(list)
    for c, f, it in zip(correct, fail, items):
        s = stats.setdefault(it["word"], np.zeros(11))
        maj = it["is_majority"]
        t = None if maj else types[(it["word"], it["gold_kana"])]
        s += [1, c, maj, c and maj, (not maj), c and not maj, f,
              t == "A", c and t == "A", t == "B", c and t == "B"]
        cell_acc[(it["word"], it["gold"])].append(c)
    nat = defaultdict(float)
    for (word, r), cs in cell_acc.items():
        nat[word] += cell_w[(word, r)] * float(np.mean(cs))
    words = sorted(stats)
    S = np.array([stats[w] for w in words])
    N = np.array([nat[w] for w in words])
    return words, S, N


def metrics_from(S, N):
    t = S.sum(axis=0)
    return {
        "acc_items": t[1] / t[0],
        "acc_majority": t[3] / t[2],
        "acc_minority": t[5] / t[4],
        "acc_min_A": t[8] / t[7] if t[7] else float("nan"),
        "acc_min_B": t[10] / t[9] if t[9] else float("nan"),
        "acc_natural": N.mean(),
        "align_fail": t[6] / t[0],
    }


def evaluate(method, items, inv, lenient=False):
    preds = load_preds(method)
    key = "correct_lenient" if lenient else "correct"
    correct = np.array([bool(preds[it["id"]][key]) for it in items])
    fail = np.array([preds[it["id"]]["pred"] is None for it in items])
    _, S, N = word_stats(correct, fail, items, _weights(items, inv), load_types())
    point = metrics_from(S, N)

    rng = np.random.default_rng(SEED)
    boot = defaultdict(list)
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(S), size=len(S))
        for k, v in metrics_from(S[idx], N[idx]).items():
            boot[k].append(v)
    return {
        k: {"point": float(point[k]),
            "ci95": [float(np.nanpercentile(boot[k], 2.5)), float(np.nanpercentile(boot[k], 97.5))]}
        for k in point
    }


def main(methods=None):
    items = load_items()
    inv = json.loads(Path("data/processed/heteronyms.json").read_text(encoding="utf-8"))
    methods = methods or sorted(p.stem for p in PRED_DIR.glob("*.jsonl"))
    res = {
        "strict": {m: evaluate(m, items, inv) for m in methods},
        "lenient": {m: evaluate(m, items, inv, lenient=True) for m in methods},
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    cols = ["acc_items", "acc_majority", "acc_minority", "acc_min_A", "acc_min_B", "acc_natural", "align_fail"]
    out = []
    for mode, title in [("strict", "Strict (standard kana spelling) — primary"),
                        ("lenient", "Lenient (long-vowel spelling ignored)")]:
        out += [f"### {title}", "", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m, r in res[mode].items():
            cells = [f"{100*r[c]['point']:.1f} [{100*r[c]['ci95'][0]:.1f}, {100*r[c]['ci95'][1]:.1f}]" for c in cols]
            out.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("")
    table = "\n".join(out)
    Path("results/table_accuracy.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
