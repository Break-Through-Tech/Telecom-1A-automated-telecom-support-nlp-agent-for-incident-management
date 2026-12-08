import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocess import clean_many, clean_text, load_vectorizer, preprocess  # noqa: E402


# ---- clean_text on individual cases ----------------------------------------

def test_removes_mentions_including_numeric():
    assert clean_text("@VerizonSupport @115714 my phone") == "my phone"


def test_removes_urls():
    assert clean_text("look https://t.co/abc123 and www.example.com/x now") == "look and now"


def test_decodes_html_entities_then_drops_symbols():
    assert clean_text("AT&amp;T bill &lt;3") == "at t bill 3"


def test_keeps_contractions_as_one_token():
    assert clean_text("I don't know, it isn’t working") == "i dont know it isnt working"


def test_lowercases_and_collapses_whitespace():
    assert clean_text("  WHY   is\tmy\nBILL so HIGH?!  ") == "why is my bill so high"


def test_keeps_numbers():
    assert clean_text("charged $45.99 twice") == "charged 45 99 twice"


def test_emoji_only_becomes_empty():
    assert clean_text("😡😡😡") == ""


def test_mention_and_link_only_becomes_empty():
    assert clean_text("@sprintcare https://t.co/xyz") == ""


@pytest.mark.parametrize("value", [None, float("nan"), "", "   "])
def test_missing_or_blank_returns_empty(value):
    assert clean_text(value) == ""


def test_non_string_input_is_converted():
    assert clean_text(12345) == "12345"


# ---- clean_many ------------------------------------------------------------

def test_clean_many_accepts_single_string():
    assert clean_many("@ATT Hello!") == ["hello"]


def test_clean_many_accepts_list_with_missing_values():
    assert clean_many(["Hi!", None, float("nan")]) == ["hi", "", ""]


def test_clean_many_accepts_none():
    assert clean_many(None) == [""]


def test_clean_many_empty_list():
    assert clean_many([]) == []


# ---- Matches the notebook output (Task #1 check) ---------------------------

def test_matches_notebook_on_100_sample_rows():
    train = pd.read_csv(ROOT / "train.csv")
    sample = train.sample(100, random_state=0)
    mismatches = 0
    for original, expected in zip(sample["text_original"], sample["text_clean"]):
        if clean_text(original) != expected:
            mismatches += 1
    assert mismatches == 0


def test_matches_notebook_on_every_training_row():
    train = pd.read_csv(ROOT / "train.csv")
    mismatches = 0
    for original, expected in zip(train["text_original"], train["text_clean"]):
        if clean_text(original) != expected:
            mismatches += 1
    assert mismatches == 0


def test_raw_test_file_cleans_to_saved_test_csv():
    raw = pd.read_csv(ROOT / "data" / "twcs_labeled_3000_2.csv")
    saved = pd.read_csv(ROOT / "test.csv")
    assert list(raw["tweet_id"]) == list(saved["tweet_id"])
    mismatches = 0
    for original, expected in zip(raw["text"], saved["text_clean"]):
        if clean_text(original) != expected:
            mismatches += 1
    assert mismatches == 0


# ---- TF-IDF transform -------------------------------------------------------

def test_preprocess_returns_one_row_per_tweet():
    vectorizer = load_vectorizer()
    cleaned, features = preprocess(["my bill is wrong", "no signal", None], vectorizer)
    assert cleaned == ["my bill is wrong", "no signal", ""]
    assert features.shape == (3, len(vectorizer.vocabulary_))


def test_preprocess_unknown_words_give_empty_row():
    vectorizer = load_vectorizer()
    _, features = preprocess("zzqx blorpt", vectorizer)
    assert features.nnz == 0
