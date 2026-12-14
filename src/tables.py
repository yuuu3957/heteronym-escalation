"""LaTeX tables for the paper, generated from results/*.json (never typed by hand).

Writes paper/tables/{accuracy,cost,pairwise}.tex, included by paper/main.tex.
"""

import json
from pathlib import Path

OUT = Path("paper/tables")
NAMES = {
    "s0_sudachi": "S0 Sudachi",
    "s1_openjtalk": "S1 pyopenjtalk",
    "s2_llm_full": "S2 LLM, every sentence",
    "s3_free": "S3-free (no candidates)",
    "s3_select": r"\textbf{S3 selective (ours)}",
}
ORDER = ["s0_sudachi", "s1_openjtalk", "s2_llm_full", "s3_free", "s3_select"]


def pct(x):
    return f"{100 * x:.1f}"


def ci(r):
    return rf"{pct(r['point'])} {{\scriptsize[{pct(r['ci95'][0])}, {pct(r['ci95'][1])}]}}"


def accuracy():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))["strict"]
    rows = []
    for k in ORDER:
        r = m[k]
        rows.append(" & ".join([NAMES[k], ci(r["acc_items"]), pct(r["acc_majority"]["point"]),
                                pct(r["acc_minority"]["point"]), pct(r["acc_min_A"]["point"]),
                                pct(r["acc_min_B"]["point"]), ci(r["acc_natural"])]) + r" \\")
    return "\n".join([
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & All items & Majority & Minority & Min.\ A & Min.\ B & Natural est. \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def cost():
    c = json.loads(Path("results/cost.json").read_text(encoding="utf-8"))
    used = {}
    for k in ("s2_llm_full", "s3_free", "s3_select"):
        es = [json.loads(line) for line in Path(f"results/llm_cache/{k}.jsonl").open(encoding="utf-8")]
        ti = sum(e["usage"]["input_tokens"] for e in es)
        to = sum(e["usage"]["output_tokens"] for e in es)
        lat = sorted(e["latency_s"] for e in es)
        used[k] = (len(es), ti / 1e6 * 0.40 + to / 1e6 * 1.60, lat[len(lat) // 2])
    b = {"s2_llm_full": c["s2"], "s3_free": c["s3_free"], "s3_select": c["s3"]}
    rows = [r"S0 Sudachi & 0 & 0 & -- & 0 & 0 \\"]
    for k in ("s2_llm_full", "s3_free", "s3_select"):
        n, usd_a, lat = used[k]
        rows.append(rf"{NAMES[k]} & {n} & {usd_a:.3f} & {lat:.2f} & {b[k]['calls']:,} & {b[k]['usd']:.4f} \\")
    return "\n".join([
        r"\begin{tabular}{lccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Set A (455 items, measured)} & \multicolumn{2}{c}{Set B (2,000 sentences, estimated)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
        r" & API calls & USD & median latency (s) & API calls & USD \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def pairwise():
    s = json.loads(Path("results/stats.json").read_text(encoding="utf-8"))["pairwise"]
    short = {"s0_sudachi": "S0", "s2_llm_full": "S2", "s3_select": "S3", "s3_free": "S3-free"}
    rows = [rf"{short[r['a']]} vs.\ {short[r['b']]} & {r['a_only_correct']} & {r['b_only_correct']} & "
            rf"{r['p']:.3f} & {r['p_holm']:.3f} \\" for r in s]
    return "\n".join([
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"Comparison (A vs.\ B) & only A correct & only B correct & $p$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("accuracy", accuracy), ("cost", cost), ("pairwise", pairwise)]:
        (OUT / f"{name}.tex").write_text(fn() + "\n", encoding="utf-8")
    print("tables written to", OUT)


if __name__ == "__main__":
    main()
