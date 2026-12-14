"""Step: estimate S2 vs S3 cost on running text (Set B) without API calls.

Trigger counts come from the real S3 pipeline (Sudachi pieces vs inventory).
Token counts are estimated with tiktoken (o200k_base, the gpt-4.1 encoding)
and calibrated on Set A, where the API reported the true usage:

  input  = tiktoken(system) + tiktoken(user) + per-call overhead
           (overhead = mean difference to the true input tokens on Set A)
  output S2 = a + b * sentence length in characters (least squares on Set A)
  output S3 = mean true output tokens per call on Set A

The constants are fitted on Set A, so the TOTAL error there is ~0 by
construction; the per-call mean absolute relative error is reported instead, so
the reader can judge how well single calls are estimated.  Prices: gpt-4.1-mini list price, USD per 1M tokens (December 2026).

Output: results/cost.json and results/table_cost.md
"""

import json
from pathlib import Path

import numpy as np
import tiktoken

from src.align import kanji_pieces
from src.llm import s2_full, s3_select
from src.methods.tools import sudachi_tokens

PRICE_IN, PRICE_OUT = 0.40, 1.60
ENC = tiktoken.get_encoding("o200k_base")


def ntok(s: str) -> int:
    return len(ENC.encode(s))


def load(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def usd(i, o):
    return i / 1e6 * PRICE_IN + o / 1e6 * PRICE_OUT


def calibrate():
    items = {it["id"]: it for it in load("data/processed/set_a.jsonl")}
    s2 = [p for p in load("results/predictions/s2_llm_full.jsonl") if "usage" in p]
    s3 = [p for p in load("results/predictions/s3_select.jsonl") if "usage" in p]

    sys2 = ntok(s2_full.SYSTEM)
    est2_in = np.array([sys2 + ntok(s2_full.user_prompt(p["text"])) for p in s2])
    true2_in = np.array([p["usage"]["input_tokens"] for p in s2])
    over2 = float(np.mean(true2_in - est2_in))
    lens = np.array([len(p["text"]) for p in s2])
    true2_out = np.array([p["usage"]["output_tokens"] for p in s2])
    b, a = np.polyfit(lens, true2_out, 1)

    s3f = [p for p in load("results/predictions/s3_free.jsonl") if "usage" in p]
    sys3f = ntok(s3_select.SYSTEM_FREE)
    est3f_in = np.array([sys3f + ntok(s3_select.user_prompt(p["text"], p["start"], p["end"], None)) for p in s3f])
    over3f = float(np.mean(np.array([p["usage"]["input_tokens"] for p in s3f]) - est3f_in))
    out3f = float(np.mean([p["usage"]["output_tokens"] for p in s3f]))

    sys3 = ntok(s3_select.SYSTEM_SELECT)
    est3_in = np.array([
        sys3 + ntok(s3_select.user_prompt(p["text"], p["start"], p["end"], p["candidates_shown"])) for p in s3
    ])
    true3_in = np.array([p["usage"]["input_tokens"] for p in s3])
    over3 = float(np.mean(true3_in - est3_in))
    out3 = float(np.mean([p["usage"]["output_tokens"] for p in s3]))

    def mare(est, true):  # per-call mean absolute relative error
        return float(np.mean(np.abs(est - true) / true))

    check = {
        "s2_input_per_call": mare(est2_in + over2, true2_in),
        "s2_output_per_call": mare(a + b * lens, true2_out),
        "s3_input_per_call": mare(est3_in + over3, true3_in),
    }
    model = {"s2_overhead": over2, "s2_out_a": float(a), "s2_out_b": float(b),
             "s3_overhead": over3, "s3_out_per_call": out3, "sys2": sys2, "sys3": sys3,
             "s3f_overhead": over3f, "s3f_out_per_call": out3f, "sys3f": sys3f}
    return model, check, len(items)


def main():
    m, check, _ = calibrate()
    sents = load("data/processed/set_b.jsonl")
    s2_in = s2_out = s3_in = s3_out = s3f_in = s3f_out = 0.0
    n_trig, n_sent_trig, n_pieces = 0, 0, 0
    from collections import Counter
    words = Counter()
    for s in sents:
        text = s["text"]
        s2_in += m["sys2"] + ntok(s2_full.user_prompt(text)) + m["s2_overhead"]
        s2_out += m["s2_out_a"] + m["s2_out_b"] * len(text)
        pieces = kanji_pieces(text, sudachi_tokens(text))
        n_pieces += len(pieces)
        trig = s3_select.triggers(text, pieces)
        n_trig += len(trig)
        n_sent_trig += bool(trig)
        for st, en in trig:
            w = text[st:en]
            words[w] += 1
            order = s3_select.candidate_order(w, s["id"])
            s3_in += m["sys3"] + ntok(s3_select.user_prompt(text, st, en, order)) + m["s3_overhead"]
            s3_out += m["s3_out_per_call"]
            s3f_in += m["sys3f"] + ntok(s3_select.user_prompt(text, st, en, None)) + m["s3f_overhead"]
            s3f_out += m["s3f_out_per_call"]

    res = {
        "n_sentences": len(sents),
        "n_kanji_pieces": n_pieces,
        "s3_calls": n_trig,
        "s3_sentences_with_trigger": n_sent_trig,
        "trigger_rate_sentences": n_sent_trig / len(sents),
        "trigger_rate_pieces": n_trig / n_pieces,
        "top_triggered_words": words.most_common(15),
        "s2": {"calls": len(sents), "input": s2_in, "output": s2_out, "usd": usd(s2_in, s2_out)},
        "s3": {"calls": n_trig, "input": s3_in, "output": s3_out, "usd": usd(s3_in, s3_out)},
        "s3_free": {"calls": n_trig, "input": s3f_in, "output": s3f_out, "usd": usd(s3f_in, s3f_out)},
        "token_ratio_s3_over_s2": (s3_in + s3_out) / (s2_in + s2_out),
        "cost_ratio_s3_over_s2": usd(s3_in, s3_out) / usd(s2_in, s2_out),
        "calibration": m,
        "calibration_check_on_set_a": check,
        "prices_usd_per_1m": {"input": PRICE_IN, "output": PRICE_OUT},
    }
    Path("results/cost.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [
        "| method | API calls | input tokens | output tokens | USD per 2,000 sentences |",
        "|---|---|---|---|---|",
        f"| S2 (every sentence) | {len(sents)} | {s2_in:,.0f} | {s2_out:,.0f} | {usd(s2_in, s2_out):.4f} |",
        f"| S3 (heteronyms only) | {n_trig} | {s3_in:,.0f} | {s3_out:,.0f} | {usd(s3_in, s3_out):.4f} |",
        f"| S3-free (no candidates) | {n_trig} | {s3f_in:,.0f} | {s3f_out:,.0f} | {usd(s3f_in, s3f_out):.4f} |",
        "",
        f"Sentences with at least one trigger: {n_sent_trig}/{len(sents)} ({100*n_sent_trig/len(sents):.1f}%); "
        f"triggered kanji pieces: {n_trig}/{n_pieces} ({100*n_trig/n_pieces:.2f}%).",
        f"Token ratio S3/S2: {100*res['token_ratio_s3_over_s2']:.1f}%; cost ratio: {100*res['cost_ratio_s3_over_s2']:.1f}%.",
        "Per-call mean absolute error of the token estimate on Set A: " + ", ".join(f"{k} {100*v:.1f}%" for k, v in check.items()),
    ]
    Path("results/table_cost.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("top triggers:", words.most_common(10))


if __name__ == "__main__":
    main()
