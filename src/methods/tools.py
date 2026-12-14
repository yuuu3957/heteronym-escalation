"""Rule-based baselines.

S0  SudachiPy 0.7.0 + sudachidict_core, SplitMode.C, reading_form()
S1  pyopenjtalk 0.4.1, run_frontend()["read"]

Each method maps a sentence to a list of (surface, reading) tokens.
"""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _sudachi():
    from sudachipy import Dictionary, SplitMode

    return Dictionary().tokenizer(mode=SplitMode.C)


def sudachi_tokens(text: str) -> list[tuple[str, str]]:
    return [(m.surface(), m.reading_form()) for m in _sudachi().tokenize(text)]


# OpenJTalk's C library cannot open a dictionary path that contains non-ASCII
# characters on Windows (e.g. a project under "桌面").  As in my HW2 project,
# copy the dictionary once to an ASCII-only location under %LOCALAPPDATA%.
_JTALK_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "heteronym-escalation" / "open_jtalk_dic_utf_8-1.11"


@lru_cache(maxsize=1)
def _pyopenjtalk():
    import pyopenjtalk

    if "OPEN_JTALK_DICT_DIR" in os.environ or os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR).isascii():
        return pyopenjtalk
    if not _JTALK_DIR.exists():
        if not os.path.exists(pyopenjtalk.OPEN_JTALK_DICT_DIR):
            pyopenjtalk._extract_dic()
        tmp = _JTALK_DIR.with_name(_JTALK_DIR.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(os.fsdecode(pyopenjtalk.OPEN_JTALK_DICT_DIR), tmp)
        tmp.rename(_JTALK_DIR)
    pyopenjtalk.OPEN_JTALK_DICT_DIR = str(_JTALK_DIR).encode("utf-8")
    return pyopenjtalk


def openjtalk_tokens(text: str) -> list[tuple[str, str]]:
    return [(n["string"], n["read"]) for n in _pyopenjtalk().run_frontend(text)]


METHODS = {
    "s0_sudachi": sudachi_tokens,
    "s1_openjtalk": openjtalk_tokens,
}
