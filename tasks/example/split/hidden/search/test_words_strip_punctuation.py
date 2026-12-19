from textstats import words


def test_words_strip_punctuation():
    assert words("Hello, world!") == ["hello", "world"]
