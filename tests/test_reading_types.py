from jamdict import Jamdict

from src.reading_types import classify

jam = Jamdict()


def test_meaning_distinguishing_pair_is_A():
    assert classify(jam, "上手", "うわて", "じょうず")[0] == "A"


def test_same_meaning_pair_is_B():
    assert classify(jam, "昨夜", "ゆうべ", "さくや")[0] == "B"
