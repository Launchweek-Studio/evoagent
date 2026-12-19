from textstats import word_count


def test_word_count_ignores_punctuation_only_tokens():
    assert word_count("Wait ... what?! -- ok") == 3
