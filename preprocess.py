"""Text cleaning and TF-IDF transform for TelcoTriage.

clean_text is copied from the preprocessing notebook (Task #4) so the agent
cleans incoming tweets exactly the way the training data was cleaned.
"""

import html
import re
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
VECTORIZER_PATH = ROOT / "models" / "vectorizer.joblib"

MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
APOSTROPHE_RE = re.compile(r"['’‘`]")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WS_RE = re.compile(r"\s+")


def is_missing(text):
    """True for None, NaN and anything that isn't usable text."""
    if text is None:
        return True
    # NaN is the only value that isn't equal to itself
    if isinstance(text, float) and text != text:
        return True
    return False


def clean_text(text):
    """Clean one tweet. Missing input comes back as an empty string."""
    if is_missing(text):
        return ""
    text = str(text)
    text = html.unescape(text)          # &amp; -> &, &lt; -> <
    text = URL_RE.sub(" ", text)        # remove t.co and other links
    text = MENTION_RE.sub(" ", text)    # remove @mentions
    text = text.lower()
    text = APOSTROPHE_RE.sub("", text)  # don't -> dont, keeps contractions as one token
    text = NON_ALNUM_RE.sub(" ", text)  # drop punctuation and special characters
    return WS_RE.sub(" ", text).strip()


def clean_many(texts):
    """Clean a single tweet or a list of tweets. Always returns a list."""
    if isinstance(texts, str) or is_missing(texts):
        texts = [texts]
    cleaned = []
    for text in texts:
        cleaned.append(clean_text(text))
    return cleaned


def load_vectorizer(path=VECTORIZER_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"No vectorizer at {path}. Run `python train_model.py` first."
        )
    return joblib.load(path)


def preprocess(texts, vectorizer):
    """Clean one tweet or a list of tweets and turn them into TF-IDF features.

    Returns (cleaned_texts, feature_matrix). The vectorizer is only used to
    transform, never refit, so it always matches what the model was trained on.
    """
    cleaned = clean_many(texts)
    features = vectorizer.transform(cleaned)
    return cleaned, features
