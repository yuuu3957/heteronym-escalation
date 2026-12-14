from src.normalize import canonical


def test_braille_long_vowels_match_standard_spelling():
    pairs = [
        ("とーじ", "とうじ"),
        ("ほー", "ほう"),
        ("しょーえき", "しょうえき"),
        ("おーきい", "おおきい"),
        ("きょー", "キョウ"),
        ("じゅー", "じゅう"),
        ("ねえさん", "ねーさん"),
    ]
    for braille, standard in pairs:
        assert canonical(braille) == canonical(standard)


def test_ei_is_not_merged():
    assert canonical("せんせい") == "せんせい"


def test_distinct_readings_stay_distinct():
    assert canonical("にんき") != canonical("ひとけ")
    assert canonical("きょう") != canonical("こんにち")
