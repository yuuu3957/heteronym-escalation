"""Map a tool's (surface, reading) tokens back to kanji spans of the sentence.

Tools segment text into words that may include okurigana (食べ / たべ), while
the evaluation target is a maximal run of kanji (食).  We split every token
into kanji / kana pieces and keep the readings of the kanji pieces, then read
off the reading of the requested span.

`ruby_segments` follows the approach of core/furigana.py in my HW2 project
(Furiyomi): kana in the surface are matched literally against the reading and
each kanji group becomes a capture group.
"""

from __future__ import annotations

import re

from src.normalize import to_hiragana

KANJI = "㐀-䶿一-鿿豈-﫿々〆ヶ"
_KANJI_RUN = re.compile(f"[{KANJI}]+")


def kanji_runs(text: str) -> list[tuple[int, int]]:
    """Maximal runs of kanji in `text` as (start, end) offsets."""
    return [m.span() for m in _KANJI_RUN.finditer(text)]


def ruby_segments(surface: str, reading: str) -> list[tuple[str, str | None]] | None:
    """Split a token into (text, reading-or-None) pieces; None if not alignable.

    食べ / たべ -> [("食", "た"), ("べ", None)]
    """
    reading = to_hiragana(reading)
    if not _KANJI_RUN.search(surface):
        return [(surface, None)]
    parts = re.split(f"([{KANJI}]+)", surface)
    pattern = "".join("(.+?)" if i % 2 else re.escape(to_hiragana(p)) for i, p in enumerate(parts))
    m = re.fullmatch(pattern, reading)
    if not m:
        return None
    groups = iter(m.groups())
    return [(p, next(groups) if i % 2 else None) for i, p in enumerate(parts) if p]


def kanji_pieces(text: str, tokens: list[tuple[str, str]]) -> list[tuple[int, int, str | None]]:
    """Kanji pieces with offsets in `text`.

    A token whose reading cannot be aligned yields one piece spanning the whole
    token with reading None.  Tokens are located left to right with str.find,
    which tolerates tools that drop or rewrite characters between tokens.
    """
    pieces = []
    pos = 0
    for surface, reading in tokens:
        if not surface:
            continue
        start = text.find(surface, pos)
        if start < 0:
            continue
        pos = start + len(surface)
        segs = ruby_segments(surface, reading)
        if segs is None:
            if _KANJI_RUN.search(surface):
                pieces.append((start, pos, None))
            continue
        off = start
        for seg_text, seg_reading in segs:
            if seg_reading is not None:
                pieces.append((off, off + len(seg_text), seg_reading))
            off += len(seg_text)
    return pieces


def span_reading(pieces, start: int, end: int) -> str | None:
    """Reading of text[start:end], or None when the tool's pieces do not tile it."""
    covered = start
    out = []
    for s, e, r in sorted(pieces):
        if e <= start or s >= end:
            continue
        if s < start or e > end or r is None or s != covered:
            return None
        out.append(r)
        covered = e
    return "".join(out) if covered == end else None
