import pytest

pytest.importorskip("jamdict", reason="jamdict is only needed to rebuild the A/B classification")

from jamdict import Jamdict  # noqa: E402

from src.reading_types import classify  # noqa: E402

jam = Jamdict()


def test_meaning_distinguishing_pair_is_A():
    assert classify(jam, "上手", "うわて", "じょうず")[0] == "A"


def test_same_meaning_pair_is_B():
    assert classify(jam, "昨夜", "ゆうべ", "さくや")[0] == "B"
