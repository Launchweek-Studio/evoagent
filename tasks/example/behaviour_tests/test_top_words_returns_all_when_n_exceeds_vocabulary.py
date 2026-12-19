from textstats import top_words


def test_top_words_returns_all_when_n_exceeds_vocabulary():
    assert top_words("b a", 5) == [("a", 1), ("b", 1)]
