"""Classify each minority reading in Set A as type A or type B using JMdict.

  A  context-determinable: the minority reading shares NO sense with the
     word's majority reading, so the reading follows from what the word means
     in context (上手: じょうず "skilful" vs うわて "superior"), or it is forced
     by the following kana (上手い -> うま).
  B  same meaning: the two readings share at least one JMdict sense, so the
     text alone does not decide between them; in Aozora Bunko the choice is
     often the author's (昨夜: さくや / ゆうべ, both "last night").

The rule is applied mechanically; B is therefore conservative (a pair that
shares any sense is B even if its other senses differ, e.g. 今日 こんにち).

A sense applies to (word, reading) if it belongs to an entry that lists both,
honours the entry's reading restrictions (re_restr), and its own stagk/stagr
restrictions.  Readings not found in JMdict are labelled "unknown".

Dictionary: JMdict as bundled in jamdict-data 1.5 (EDRDG, CC BY-SA 4.0).
Output: data/processed/reading_types.csv (one row per (word, minority reading)).
Manual overrides, each with a reason, live in OVERRIDES below.
"""

import csv
import json
from pathlib import Path

from jamdict import Jamdict

from src.normalize import canonical

# Only readings that JMdict does not list for this spelling are labelled by hand.
# (word, minority reading) -> (type, reason)
OVERRIDES: dict[tuple[str, str], tuple[str, str]] = {
    ("一時", "いちどき"): ("A", "いちどき means 'all at once, simultaneously' (一時に), a sense いちじ lacks"),
    ("上手", "うま"): ("A", "kanji part of 上手い (うまい); the reading is forced by the following い"),
    ("美味", "びみ"): ("A", "majority うま is the kanji part of 美味い; びみ is the noun 美味, distinguished by the following kana"),
    ("如何", "いかが"): ("A", "majority いか comes from 如何に/如何なる; いかが (如何ですか) is distinguished by the following kana"),
    ("如何", "いかん"): ("A", "majority いか comes from 如何に/如何なる; いかん (如何せん, 如何ともしがたい) is distinguished by the construction"),
    ("大人", "うし"): ("A", "うし is an honorific for scholars, used after a name (e.g. 県居大人); not 'adult'"),
    ("右手", "めて"): ("B", "めて is an archaic reading of 'right hand' (also written 馬手); same meaning as みぎて"),
    ("懐中", "ふところ"): ("B", "ふところ is a meaning-based reading (jukujikun) given by the author; same referent as かいちゅう (inside one's clothing)"),
    ("生命", "せいめい"): ("B", "majority いのち is a meaning-based reading of 生命 given by authors; both mean 'life'"),
}


def senses_for(jam, word: str, reading: str) -> dict[tuple[int, int], str]:
    """{(entry id, sense index): glosses} of senses that apply to word read as reading."""
    out = {}
    target = canonical(reading)
    for e in jam.lookup(word).entries:
        if word not in [k.text for k in e.kanji_forms]:
            continue
        kana = [k for k in e.kana_forms if canonical(k.text) == target and (not k.restr or word in k.restr)]
        if not kana:
            continue
        kana_text = kana[0].text
        for i, s in enumerate(e.senses):
            if s.stagk and word not in s.stagk:
                continue
            if s.stagr and kana_text not in s.stagr:
                continue
            out[(int(e.idseq), i)] = "; ".join(g.text for g in s.gloss[:3])
    return out


def classify(jam, word, minority, majority):
    s_min = senses_for(jam, word, minority)
    s_maj = senses_for(jam, word, majority)
    if not s_min or not s_maj:
        return "unknown", s_min, s_maj, {}
    shared = {k: v for k, v in s_min.items() if k in s_maj}
    return ("B" if shared else "A"), s_min, s_maj, shared


def main():
    jam = Jamdict()
    items = [json.loads(line) for line in Path("data/processed/set_a.jsonl").open(encoding="utf-8")]
    majority = {it["word"]: it["gold_kana"] for it in items if it["is_majority"]}
    cells = sorted({(it["word"], it["gold_kana"]) for it in items if not it["is_majority"]})
    rows = []
    for word, reading in cells:
        maj = majority[word]
        t, s_min, s_maj, shared = classify(jam, word, reading, maj)
        auto = t
        reason = ""
        if (word, reading) in OVERRIDES:
            t, reason = OVERRIDES[(word, reading)]
        rows.append({
            "word": word, "minority_reading": reading, "majority_reading": maj,
            "type": t, "auto_type": auto, "override_reason": reason,
            "shared_senses": " | ".join(shared.values()),
            "minority_senses": " | ".join(s_min.values()),
            "majority_senses": " | ".join(s_maj.values()),
            "jmdict_ids": " ".join(sorted({str(k[0]) for k in {**s_min, **s_maj}})),
        })
    out = Path("data/processed/reading_types.csv")
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter(r["type"] for r in rows), "->", out)


if __name__ == "__main__":
    main()
