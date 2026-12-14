"""Split works into dev / test and collect reading statistics on the dev split.

* Split is by WORK (file), never by sentence, so test sentences come from works
  never seen when the trigger list is built.  30% dev, 70% test, seed 42.
* For every multi-kanji surface (>= 2 characters) in the dev split we count its
  canonical gold readings.  Output: data/interim/dev_reading_counts.json
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.normalize import canonical

SEED = 42
DEV_FRACTION = 0.30
INTERIM = Path("data/interim")


def main():
    works = set()
    with (INTERIM / "sentences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            works.add(json.loads(line)["work"])
    works = sorted(works)
    rng = random.Random(SEED)
    rng.shuffle(works)
    n_dev = int(len(works) * DEV_FRACTION)
    dev = set(works[:n_dev])
    split = {w: ("dev" if w in dev else "test") for w in works}
    (INTERIM / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=0), encoding="utf-8")

    counts: dict[str, Counter] = defaultdict(Counter)
    n_sent = Counter()
    with (INTERIM / "sentences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sp = split[d["work"]]
            n_sent[sp] += 1
            if sp != "dev":
                continue
            for s in d["spans"]:
                if len(s["surface"]) >= 2:
                    counts[s["surface"]][canonical(s["gold"])] += 1
    out = {k: dict(v) for k, v in counts.items() if sum(v.values()) >= 10}
    (INTERIM / "dev_reading_counts.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("works", len(works), "dev", n_dev, "sentences", dict(n_sent), "surfaces>=10", len(out))


if __name__ == "__main__":
    main()
