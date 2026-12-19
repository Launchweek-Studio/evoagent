from textstats import words


def test_words_keep_inner_apostrophes():
    assert words("Don't stop, it's 'quoted'.") == ["don't", "stop", "it's", "quoted"]
