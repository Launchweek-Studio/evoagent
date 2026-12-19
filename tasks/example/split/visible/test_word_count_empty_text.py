from textstats import word_count


def test_word_count_empty_text():
    assert word_count("") == 0 and word_count("   \n\t") == 0
