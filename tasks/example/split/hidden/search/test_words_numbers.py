from textstats import words


def test_words_numbers():
    assert words("version 2 of 3") == ["version", "2", "of", "3"]
