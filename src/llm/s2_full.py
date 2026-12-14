"""S2: send every sentence to the LLM and ask for word segmentation with readings.

The LLM returns the same kind of (surface, reading) tokens as the rule-based
tools, so its output goes through exactly the same alignment and scoring
(src.align), keeping the comparison fair.
"""

from __future__ import annotations

import json

SYSTEM = """You annotate Japanese text with readings.
Split the user's sentence into words and give the reading of each word in hiragana, as it should be read in this context.
Return JSON only: {"tokens": [["word", "reading"], ...]}.
Rules:
- Concatenating the words must reproduce the sentence exactly (including punctuation and kana).
- For words without kanji, repeat the word as its reading.
- Use standard kana spelling (e.g. きょう, not きょー)."""


def user_prompt(text: str) -> str:
    return text


def parse(raw: str) -> list[tuple[str, str]] | None:
    """Tokens from the LLM's JSON, or None if malformed."""
    try:
        data = json.loads(raw)
        toks = data["tokens"]
        out = []
        for t in toks:
            if not (isinstance(t, list) and len(t) == 2 and all(isinstance(x, str) for x in t)):
                return None
            out.append((t[0], t[1]))
        return out
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
