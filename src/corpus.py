"""Parse the NDL furigana corpus (Aozora Bunko edition) into sentences with kanji spans.

Each corpus file is a sequence of blocks:
    行番号: N
    <sentence>\t\t[入力文]
    \t<reading of whole sentence>\t[入力 読み]
    <segment>\t<reading>\t<type>      (repeated; type in 漢字 / ひらがな / 記号 / 分かち書き / ...)

We keep, for each sentence, the raw text and the list of kanji segments with
their character offsets and gold (braille-derived) readings.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

KANJI_TYPES = {"漢字"}


@dataclass
class Span:
    start: int      # char offset in sentence
    end: int        # exclusive
    surface: str
    gold: str       # braille-style kana reading from the corpus


@dataclass
class Sentence:
    sid: str        # "<work_id>:<line no>"
    work: str       # relative path of the source file
    text: str
    spans: list[Span]


def _decode_name(name: str) -> str:
    """Folder names in the zip are encoded as #Uxxxx sequences."""
    return re.sub(r"#U([0-9a-fA-F]{4,5})", lambda m: chr(int(m.group(1), 16)), name)


def parse_file(path: Path, root: Path) -> list[Sentence]:
    work = "/".join(_decode_name(p) for p in path.relative_to(root).parts)
    out: list[Sentence] = []
    lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.startswith("行番号:"):
            i += 1
            continue
        lineno = line.split(":", 1)[1].strip().split("\t")[0]
        if i + 2 >= len(lines):
            break
        text = lines[i + 1].split("\t")[0]
        i += 3
        spans: list[Span] = []
        pos = 0
        ok = True
        while i < len(lines) and not lines[i].startswith("行番号:"):
            cols = lines[i].split("\t")
            i += 1
            if len(cols) < 3:
                continue
            seg, reading, typ = cols[0], cols[1], cols[2]
            if typ == "分かち書き" or seg == "":
                continue
            found = text.find(seg, pos)
            if found != pos:          # segment does not continue the sentence: skip sentence
                ok = False
                continue
            if typ in KANJI_TYPES:
                spans.append(Span(pos, pos + len(seg), seg, reading.strip()))
            pos += len(seg)
        if ok and pos == len(text) and text:
            out.append(Sentence(f"{work}:{lineno}", work, text, spans))
    return out


def iter_corpus(root: Path):
    for path in sorted(root.rglob("*.txt")):
        yield from parse_file(path, root)


def dump_jsonl(sentences, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for s in sentences:
            d = asdict(s)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: Path) -> list[Sentence]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            d["spans"] = [Span(**s) for s in d["spans"]]
            out.append(Sentence(**d))
    return out
