from src.align import kanji_pieces, kanji_runs, ruby_segments, span_reading


def test_kanji_runs():
    assert kanji_runs("夜の公園は人気がない") == [(0, 1), (2, 4), (5, 7)]


def test_ruby_segments_strips_okurigana():
    assert ruby_segments("食べ", "タベ") == [("食", "た"), ("べ", None)]
    assert ruby_segments("人気", "ニンキ") == [("人気", "にんき")]


def test_ruby_segments_unalignable():
    assert ruby_segments("食べ", "ノミ") is None


def test_span_reading_single_token():
    text = "今日は雨だ"
    pieces = kanji_pieces(text, [("今日", "キョウ"), ("は", "ハ"), ("雨", "アメ"), ("だ", "ダ")])
    assert span_reading(pieces, 0, 2) == "きょう"


def test_span_reading_joins_tokens_inside_span():
    text = "魚市場へ"
    pieces = kanji_pieces(text, [("魚", "サカナ"), ("市場", "イチバ"), ("へ", "ヘ")])
    assert span_reading(pieces, 0, 3) == "さかないちば"
    assert span_reading(pieces, 1, 3) == "いちば"


def test_span_reading_fails_when_token_crosses_span():
    text = "魚市場へ"
    pieces = kanji_pieces(text, [("魚市場", "ウオイチバ"), ("へ", "ヘ")])
    assert span_reading(pieces, 1, 3) is None
