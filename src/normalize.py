"""Reading normalisation.

The corpus readings come from Japanese braille, which writes most long vowels
with a bar (当時 -> とーじ, 方 -> ほー) instead of the standard kana spelling
(とうじ, ほう). Tools and LLMs output standard spelling. To compare the two
fairly, both sides are mapped to one canonical form:

  * katakana -> hiragana
  * a vowel-lengthening kana is replaced by "ー" when it repeats the vowel of
    the previous mora: o-row + (う|お), u-row + う, a-row + あ, i-row + い,
    e-row + え.  ("えい" is NOT merged, following braille conventions.)

The mapping is applied identically to gold and predicted readings, so it can
only merge spellings, never favour one method.
"""

_KATA_START, _KATA_END = 0x30A1, 0x30F6

_ROWS = {
    "a": "あかさたなはまやらわがざだばぱぁゃ",
    "i": "いきしちにひみりぎじぢびぴぃ",
    "u": "うくすつぬふむゆるぐずづぶぷぅゅっ",
    "e": "えけせてねへめれげぜでべぺぇ",
    "o": "おこそとのほもよろをごぞどぼぽぉょ",
}
_VOWEL = {ch: v for v, chars in _ROWS.items() for ch in chars}
_LENGTHENERS = {"a": "あー", "i": "いー", "u": "うー", "e": "えー", "o": "うおー"}


def to_hiragana(text: str) -> str:
    return "".join(
        chr(ord(c) - 0x60) if _KATA_START <= ord(c) <= _KATA_END else c for c in text
    )


def canonical(reading: str) -> str:
    s = to_hiragana(reading.strip()).replace(" ", "").replace("　", "")
    out: list[str] = []
    prev_vowel = None
    for ch in s:
        if prev_vowel and ch in _LENGTHENERS[prev_vowel]:
            out.append("ー")
            continue  # vowel stays the same
        out.append(ch)
        prev_vowel = _VOWEL.get(ch)
    return "".join(out)
