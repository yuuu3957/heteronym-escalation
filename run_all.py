"""Regenerate every number, table and figure in the paper with one command.

    python run_all.py              # from data/processed + LLM cache (no API calls, no cost)
    python run_all.py --from-raw   # also rebuild the datasets from the raw corpus first
                                   # (needs scripts/download_data.py; takes a few minutes)

LLM outputs are read from results/llm_cache/; nothing here calls the API.
"""

import argparse
import time


def step(name, fn, *args):
    t = time.perf_counter()
    print(f"== {name}")
    fn(*args)
    print(f"   ({time.perf_counter() - t:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-raw", action="store_true", help="rebuild data/processed from the raw corpus")
    args = ap.parse_args()

    if args.from_raw:
        from src import build_datasets, corpus_build, heteronyms, reading_types, split_and_stats

        step("parse corpus", corpus_build.main)
        step("split works, count dev readings", split_and_stats.main)
        step("heteronym inventory (dev)", heteronyms.main)
        step("evaluation sets (test)", build_datasets.main)
        step("reading types A/B (JMdict)", reading_types.main)

    from src import cost, evaluate, figures, run_llm, run_tools, stats, tables

    step("S0, S1 rule-based baselines", run_tools.main)
    for m in ("s2", "s3", "s3free"):
        step(f"{m} from LLM cache", run_llm.main, [m])
    step("accuracy with 95% CIs", evaluate.main)
    step("cost on running text", cost.main)
    step("hypothesis tests and error analysis", stats.main)
    step("figures", figures.main)
    step("LaTeX tables", tables.main)
    print("\nAll results regenerated in results/ and paper/figures/.")


if __name__ == "__main__":
    main()
