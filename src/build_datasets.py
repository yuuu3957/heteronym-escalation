"""Build the two evaluation sets from the TEST split (works unseen by the inventory).

Set A (target-word set): for the N_WORDS most frequent heteronyms (by dev count)
that have >= PER_READING test sentences for at least two readings, sample up to
PER_READING sentences per reading.  One target span per item.  This stratified
design lets us report minority-reading accuracy; frequency-weighted accuracy is
recovered later by re-weighting with dev reading frequencies.

Set B (natural text): N_B sentences sampled uniformly from the test split,
excluding Set A sentences.  Used only to measure trigger rate and token cost.

Each Set A item also gets `gold_kana`, the gold reading in standard kana
spelling (きょう rather than the braille-style きょー).  It is restored from the
Sudachi dictionary entry of the word whose reading has the same canonical form;
the script stops if that entry is missing or ambiguous, so every restoration is
unique.

Outputs: data/processed/set_a.jsonl, data/processed/set_b.jsonl
"""

import json
import random
from collections import defaultdict
from pathlib import Path

from sudachipy import Dictionary

from src.normalize import canonical, to_hiragana

SEED = 42
N_WORDS = 40
PER_READING = 5
N_B = 2000
MIN_LEN, MAX_LEN = 8, 120

P = Path("data/processed")


def standard_spelling(dic: Dictionary, word: str, canon: str) -> str:
    forms = {to_hiragana(m.reading_form()) for m in dic.lookup(word) if canonical(m.reading_form()) == canon}
    if len(forms) != 1:
        raise ValueError(f"cannot restore a unique spelling for {word} / {canon}: {forms}")
    return forms.pop()


def main():
    inv = json.loads((P / "heteronyms.json").read_text(encoding="utf-8"))
    split = json.loads(Path("data/interim/split.json").read_text(encoding="utf-8"))

    # pool[word][reading] = list of (sentence dict, span dict)
    pool: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    test_sents = []
    with Path("data/interim/sentences.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if split[d["work"]] != "test":
                continue
            if not (MIN_LEN <= len(d["text"]) <= MAX_LEN):
                continue
            test_sents.append(d)
            for s in d["spans"]:
                w = s["surface"]
                if w in inv:
                    r = canonical(s["gold"])
                    if r in inv[w]["readings"]:
                        pool[w][r].append((d, s))

    dic = Dictionary()
    rng = random.Random(SEED)
    items, used = [], set()
    chosen_words = []
    for w in inv:  # already ordered by dev frequency
        rs = [r for r in inv[w]["readings"] if len(pool[w][r]) >= PER_READING]
        if len(rs) < 2:
            continue
        chosen_words.append(w)
        for r in rs:
            cands = [x for x in pool[w][r] if x[0]["sid"] not in used]
            for d, s in rng.sample(cands, min(PER_READING, len(cands))):
                used.add(d["sid"])
                items.append({
                    "id": f"A{len(items):04d}",
                    "sid": d["sid"],
                    "text": d["text"],
                    "word": w,
                    "start": s["start"],
                    "end": s["end"],
                    "gold": r,
                    "gold_kana": standard_spelling(dic, w, r),
                    "is_majority": r == inv[w]["majority"],
                })
        if len(chosen_words) == N_WORDS:
            break

    with (P / "set_a.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    rest = [d for d in test_sents if d["sid"] not in used]
    b = rng.sample(rest, N_B)
    with (P / "set_b.jsonl").open("w", encoding="utf-8") as f:
        for i, d in enumerate(b):
            f.write(json.dumps({"id": f"B{i:04d}", "sid": d["sid"], "text": d["text"]}, ensure_ascii=False) + "\n")

    n_min = sum(not it["is_majority"] for it in items)
    print(f"Set A: {len(items)} items, {len(chosen_words)} words, {n_min} minority-reading items")
    print(f"Set B: {len(b)} sentences")


if __name__ == "__main__":
    main()
