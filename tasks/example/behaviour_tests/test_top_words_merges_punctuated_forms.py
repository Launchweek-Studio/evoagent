from textstats import top_words


def test_top_words_merges_punctuated_forms():
    assert top_words("Hello, world! Hello.", 1) == [("hello", 2)]
