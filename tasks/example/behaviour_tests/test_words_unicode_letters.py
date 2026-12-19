from textstats import words


def test_words_unicode_letters():
    assert words("Café, naïve façade!") == ["café", "naïve", "façade"]
