from textstats import top_words


def test_top_words_breaks_ties_alphabetically():
    assert top_words("b a c a b", 2) == [("a", 2), ("b", 2)]
