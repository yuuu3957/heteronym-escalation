"""Run an LLM method on Set A.

  python -m src.run_llm s2              # read cached responses only (no API calls, no cost)
  python -m src.run_llm s2 --live --limit 10     # call the API for the first 10 items
  python -m src.run_llm s2 --live --max-calls 600 # full run with a hard cap on API calls
  python -m src.run_llm s3 --live      # S3: selective escalation with candidate readings
  python -m src.run_llm s3free --live  # S3-free: same, without candidates (ablation)

On Set A, S3 queries only the TARGET word of each sentence (accuracy is scored
on the target only); how many words S3 would query in running text is measured
separately on Set B without API calls (src/cost.py).

Output: results/predictions/<method>.jsonl (same record format as run_tools,
plus the cache key, token usage and latency of the call) with status
"ok" | "align_fail" | "bad_json" | "not_run".
Rebuilding this file from the cache (without --live) is free.
"""

import argparse
import json
from pathlib import Path

from src.align import kanji_pieces, span_reading
from src.llm import s2_full, s3_select
from src.llm.client import BudgetExceeded, CachedLLM, CacheMiss
from src.methods.tools import sudachi_tokens
from src.normalize import to_hiragana
from src.records import make_record
from src.run_tools import load_set_a

OUT = Path("results/predictions")
METHOD_NAMES = {"s2": "s2_llm_full", "s3": "s3_select", "s3free": "s3_free"}


def run_s2(items, llm):
    for it in items:
        try:
            entry = llm.ask(s2_full.SYSTEM, s2_full.user_prompt(it["text"]))
        except (CacheMiss, BudgetExceeded):
            yield make_record(it, None, "not_run")
            continue
        meta = {"cache_key": entry["key"], "usage": entry["usage"], "latency_s": entry["latency_s"]}
        toks = s2_full.parse(entry["text"])
        if toks is None:
            yield make_record(it, None, "bad_json", raw=entry["text"], **meta)
            continue
        r = span_reading(kanji_pieces(it["text"], toks), it["start"], it["end"])
        yield make_record(it, r, "ok" if r else "align_fail", tokens=toks, **meta)


def run_s3(items, llm, with_candidates=True):
    system = s3_select.SYSTEM_SELECT if with_candidates else s3_select.SYSTEM_FREE
    for it in items:
        text, start, end = it["text"], it["start"], it["end"]
        toks = sudachi_tokens(text)
        pieces = kanji_pieces(text, toks)
        base = span_reading(pieces, start, end)  # Sudachi's reading (S0)
        trig = s3_select.triggers(text, pieces)
        info = {"triggered": (start, end) in trig, "n_triggers_in_sentence": len(trig),
                "sudachi_reading": to_hiragana(base) if base else None}
        if not info["triggered"]:
            yield make_record(it, base, "not_triggered" if base else "align_fail", tokens=toks, **info)
            continue
        cands = s3_select.candidates(text[start:end])
        order = s3_select.candidate_order(text[start:end], it["id"]) if with_candidates else None
        try:
            entry = llm.ask(system, s3_select.user_prompt(text, start, end, order))
        except (CacheMiss, BudgetExceeded):
            yield make_record(it, None, "not_run", **info)
            continue
        meta = {"cache_key": entry["key"], "usage": entry["usage"], "latency_s": entry["latency_s"],
                "llm_answer": entry["text"]}
        if with_candidates:
            meta["candidates_shown"] = order
            meta["gold_position"] = order.index(it["gold_kana"]) if it["gold_kana"] in order else None
        ans = s3_select.parse(entry["text"])
        ans = to_hiragana(ans) if ans else None
        if ans is None:
            yield make_record(it, base, "bad_json", tokens=toks, **info, **meta)
        elif with_candidates and ans not in cands:
            yield make_record(it, base, "invalid_answer", tokens=toks, **info, **meta)
        else:
            yield make_record(it, ans, "ok", tokens=toks, **info, **meta)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=sorted(METHOD_NAMES))
    ap.add_argument("--live", action="store_true", help="allow real API calls (costs money)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items")
    ap.add_argument("--max-calls", type=int, default=600, help="hard cap on real API calls")
    args = ap.parse_args(argv)

    name = METHOD_NAMES[args.method]
    items = load_set_a()
    if args.limit:
        items = items[: args.limit]
    llm = CachedLLM(name, live=args.live, max_calls=args.max_calls)
    if args.method == "s2":
        recs = list(run_s2(items, llm))
    else:
        recs = list(run_s3(items, llm, with_candidates=(args.method == "s3")))

    # pilot runs (--limit) go to results/pilot/ so they never mix with full results
    out_dir = Path("results/pilot") if args.limit else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_run = sum(r["status"] != "not_run" for r in recs)
    print(f"{name}: {n_run}/{len(recs)} items answered, {llm.calls} new API calls")
    if n_run < len(recs):
        print("Some items were not run (no cached response). Use --live to call the API.")


if __name__ == "__main__":
    main()
