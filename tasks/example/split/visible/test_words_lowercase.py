from textstats import words


def test_words_lowercase():
    assert words("ABC Def gHi") == ["abc", "def", "ghi"]
