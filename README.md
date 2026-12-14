# Selective LLM Escalation for Japanese Heteronym Readings

HW3 mini-thesis. How much reading accuracy can be recovered, and at what API cost,
when an LLM is called **only** for heteronyms (同形異音語) during furigana annotation?

> Work in progress. Sections marked TODO are filled in as the pipeline is completed.

## Environment

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Data

The corpus is the NDL Lab furigana corpus, Aozora Bunko edition
([ndl-lab/huriganacorpus-aozora](https://github.com/ndl-lab/huriganacorpus-aozora), "No Copyright").
Gold readings come from braille transcriptions made for visually impaired readers.

```bash
python scripts/download_data.py      # ~240 MB download, ~1.4 GB unzipped, into data/raw/
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Parse corpus | `python -m src.corpus_build` | `data/interim/sentences.jsonl` |
| 2. Split works 30/70 (seed 42), count dev readings | `python -m src.split_and_stats` | `data/interim/split.json`, `dev_reading_counts.json` |
| 3. Heteronym inventory (dev only) | `python -m src.heteronyms` | `data/processed/heteronyms.json` |
| 4. Evaluation sets (test only) | `python -m src.build_datasets` | `data/processed/set_a.jsonl`, `set_b.jsonl` |
| 5. Methods, scoring, figures | TODO | TODO |

`data/processed/` is committed, so steps 1–4 can be skipped when only reproducing the results.

## Random seeds

All sampling uses seed 42 (`SEED` in each script).

## Repository layout

```
src/        pipeline code
scripts/    data download
data/       processed/ is committed; raw/ and interim/ are git-ignored
paper/      LaTeX source (TODO)
```
