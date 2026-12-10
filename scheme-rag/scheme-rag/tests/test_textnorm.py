import pytest

from schemerag.textnorm import detect_language, normalize, tokenize


def test_tokenize_keeps_vowel_signs_and_drops_danda():
    # A naive \w+ would split these words at the matras and keep the danda.
    assert tokenize("दस्तावेज़ चाहिए।") == ["दस्तावेज", "चाहिए"]


def test_telugu_words_stay_whole():
    assert tokenize("అవసరమైన పత్రాలు") == ["అవసరమైన", "పత్రాలు"]


def test_numbers_and_rupee_sign_are_normalised():
    assert tokenize("₹६,०००") == ["rs", "6000"]
    assert tokenize("౧౮ సంవత్సరాలు")[0] == "18"


def test_spelling_variants_collapse():
    assert tokenize("कहाँ") == tokenize("कहां")  # chandrabindu vs anusvara
    assert normalize("ज़") == normalize("ज")  # nukta


@pytest.mark.parametrize(
    "text, expected",
    [
        ("What documents are needed for PM-KISAN?", "en"),
        ("पीएम किसान के लिए कौन से दस्तावेज़ चाहिए?", "hi"),
        ("పీఎం కిసాన్ కోసం ఏ పత్రాలు కావాలి?", "te"),
        ("pm kisaan ke liye kya documents chahiye", "hinglish"),
        ("ujjwala yojana ki ela darakhastu cheyali", "tenglish"),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected
