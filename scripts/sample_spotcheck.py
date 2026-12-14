"""Draw the 50-item sample used for the manual gold-label spot check (seed 42).

The judgements in data/processed/gold_spotcheck.csv were made by the AI
assistant (Claude) reading each sentence: "plausible" = the gold reading fits
the sentence; "marginal" = another reading is more usual but the gold reading
is still possible; "wrong" = the gold reading does not fit.
"""

import json
import random
from pathlib import Path

items = [json.loads(line) for line in Path("data/processed/set_a.jsonl").open(encoding="utf-8")]
for it in random.Random(42).sample(items, 50):
    print(it["id"], it["word"], it["gold_kana"], it["text"], sep="\t")
