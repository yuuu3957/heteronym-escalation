"""Hypothesis tests and error analysis (RQ1-RQ3).

H1  majority vs minority accuracy of the rule-based tools.
    Criterion fixed in the plan: gap >= 30 points and p < 0.05.
    Fisher's exact test (items) and a word-level cluster bootstrap CI of the gap.
H2  S3 vs S2.  Criterion: accuracy recovery >= 80% and token ratio <= 30% on
    running text.  recovery = (acc_S3 - acc_S0) / (acc_S2 - acc_S0), reported on
    the stratified items and on the natural-distribution estimate.
H3  S3 errors are mainly trigger misses.  Criterion: "trigger miss" is the
    largest error category.
Pairwise accuracy differences: exact McNemar tests (binomial on discordant
pairs) with Holm correction over the planned comparisons.

Output: results/stats.json, results/table_stats.md
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

from src.evaluate import load_items, load_types

SEED = 42
N_BOOT = 10_000
PAIRS = [("s3_select", "s0_sudachi"), ("s3_select", "s2_llm_full"),
         ("s2_llm_full", "s0_sudachi"), ("s3_select", "s3_free")]


def preds(m):
    with Path(f"results/predictions/{m}.jsonl").open(encoding="utf-8") as f:
        return {d["id"]: d for d in map(json.loads, f)}


def mcnemar(a, b):
    wins = sum(a[i]["correct"] and not b[i]["correct"] for i in a)
    losses = sum(b[i]["correct"] and not a[i]["correct"] for i in a)
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return wins, losses, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def h1(items, method):
    p = preds(method)
    maj = [p[it["id"]]["correct"] for it in items if it["is_majority"]]
    mino = [p[it["id"]]["correct"] for it in items if not it["is_majority"]]
    gap = np.mean(maj) - np.mean(mino)
    _, pf = fisher_exact([[sum(maj), len(maj) - sum(maj)], [sum(mino), len(mino) - sum(mino)]])
    by_word = defaultdict(lambda: np.zeros(4))
    for it in items:
        c = p[it["id"]]["correct"]
        by_word[it["word"]] += [it["is_majority"], c and it["is_majority"], not it["is_majority"], c and not it["is_majority"]]
    W = np.array(list(by_word.values()))
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_BOOT):
        t = W[rng.integers(0, len(W), len(W))].sum(axis=0)
        boots.append(t[1] / t[0] - t[3] / t[2])
    return {"gap": float(gap), "fisher_p": float(pf),
            "gap_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "supported": bool(gap >= 0.30 and pf < 0.05)}


def h3(items):
    types = load_types()
    p = preds("s3_select")
    cat = Counter()
    for it in items:
        d = p[it["id"]]
        if d["correct"]:
            continue
        if d["status"] == "not_triggered":
            cat["trigger miss"] += 1
        elif d["status"] == "align_fail":
            cat["segmentation mismatch"] += 1
        elif d["status"] in ("invalid_answer", "bad_json"):
            cat["invalid LLM answer"] += 1
        elif it["is_majority"]:
            cat["LLM wrong: majority reading"] += 1
        else:
            cat[f"LLM wrong: minority type {types[(it['word'], it['gold_kana'])]}"] += 1
    total = sum(cat.values())
    largest = cat.most_common(1)[0][0]
    return {"errors": dict(cat.most_common()), "total_errors": total,
            "largest": largest, "supported": largest == "trigger miss"}


def main():
    items = load_items()
    metrics = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))["strict"]
    cost = json.loads(Path("results/cost.json").read_text(encoding="utf-8"))

    res = {"H1": {m: h1(items, m) for m in ("s0_sudachi", "s1_openjtalk")}}

    rec = {}
    for k in ("acc_items", "acc_natural"):
        s0, s2, s3 = (metrics[m][k]["point"] for m in ("s0_sudachi", "s2_llm_full", "s3_select"))
        rec[k] = {"s0": s0, "s2": s2, "s3": s3, "recovery": (s3 - s0) / (s2 - s0) if s2 != s0 else None}
    tr = cost["token_ratio_s3_over_s2"]
    res["H2"] = {"recovery": rec, "token_ratio_set_b": tr,
                 "supported_items": bool(rec["acc_items"]["recovery"] >= 0.8 and tr <= 0.3),
                 "supported_natural": bool(rec["acc_natural"]["recovery"] >= 0.8 and tr <= 0.3)}

    raw = [mcnemar(preds(a), preds(b)) for a, b in PAIRS]
    adj = holm([r[2] for r in raw])
    res["pairwise"] = [{"a": a, "b": b, "a_only_correct": w, "b_only_correct": l, "p": p, "p_holm": q}
                       for (a, b), (w, l, p), q in zip(PAIRS, raw, adj)]
    res["H3"] = h3(items)
    Path("results/stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    md = ["### H1: majority vs minority accuracy", "",
          "| method | gap (points) | 95% CI (word bootstrap) | Fisher p | supported |", "|---|---|---|---|---|"]
    for m, r in res["H1"].items():
        md.append(f"| {m} | {100*r['gap']:.1f} | [{100*r['gap_ci95'][0]:.1f}, {100*r['gap_ci95'][1]:.1f}] | {r['fisher_p']:.1e} | {r['supported']} |")
    md += ["", "### H2: S3 vs S2", "",
           "| accuracy measure | S0 | S2 | S3 | recovery |", "|---|---|---|---|---|"]
    for k, r in rec.items():
        md.append(f"| {k} | {100*r['s0']:.1f} | {100*r['s2']:.1f} | {100*r['s3']:.1f} | {100*r['recovery']:.0f}% |")
    md += ["", f"Token ratio S3/S2 on running text: {100*tr:.1f}%. "
               f"Supported on stratified items: {res['H2']['supported_items']}; on natural distribution: {res['H2']['supported_natural']}.",
           "", "### Pairwise (exact McNemar, Holm-corrected)", "",
           "| comparison | only A correct | only B correct | p | p (Holm) |", "|---|---|---|---|---|"]
    for r in res["pairwise"]:
        md.append(f"| {r['a']} vs {r['b']} | {r['a_only_correct']} | {r['b_only_correct']} | {r['p']:.4f} | {r['p_holm']:.4f} |")
    md += ["", "### H3: S3 error categories", "", "| category | errors |", "|---|---|"]
    for k, v in res["H3"]["errors"].items():
        md.append(f"| {k} | {v} |")
    md.append(f"\nLargest category: {res['H3']['largest']} (H3 supported: {res['H3']['supported']}).")
    Path("results/table_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
