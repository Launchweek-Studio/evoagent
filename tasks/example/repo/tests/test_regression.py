"""The repo's existing tests: the regression suite. They pass on the base commit."""
from textstats import top_words, word_count, words


def test_words_lowercases():
    assert words("Mixed CASE text") == ["mixed", "case", "text"]


def test_word_count_plain():
    assert word_count("one two three") == 3


def test_top_words_plain():
    assert top_words("b a b", 1) == [("b", 2)]
