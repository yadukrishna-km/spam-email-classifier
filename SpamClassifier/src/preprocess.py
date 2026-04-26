import re
import string
from typing import Dict

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize


_SPAM_STOPWORD_EXCEPTIONS = {
    # keep common "spam indicator" tokens even if they appear in stopwords lists
    "free",
    "win",
    "winner",
    "won",
    "prize",
    "urgent",
    "claim",
    "now",
    "offer",
    "cash",
    "guaranteed",
}


def _ensure_nltk_data() -> None:
    """
    Ensure required NLTK corpora/tokenizers are available.
    This runs quickly when resources are already present.
    """
    required = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, pkg in required:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", flags=re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(\+?\d{1,3}[\s\-]?)?(\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}\b"
)
_CURRENCY_RE = re.compile(r"[₹$£€]")
_DIGIT_RE = re.compile(r"\d")


def clean_text(text: str) -> str:
    """
    Clean a raw message string into normalized text for ML.

    Steps (in order):
    1) Lowercase
    2) Remove URLs
    3) Remove email addresses
    4) Remove phone numbers
    5) Remove special characters
    6) Remove punctuation
    7) Normalize whitespace
    8) Tokenize
    9) Remove stopwords (keep spam-indicator words)
    10) Stem tokens
    11) Join back
    """
    _ensure_nltk_data()

    if text is None:
        return ""

    s = str(text)
    s = s.lower()
    s = _URL_RE.sub(" ", s)
    s = _EMAIL_RE.sub(" ", s)
    s = _PHONE_RE.sub(" ", s)

    # remove special characters (keep spaces/digits/letters)
    s = re.sub(r"[^a-z0-9\s]", " ", s)

    # remove punctuation (defensive; most already removed above)
    s = s.translate(str.maketrans("", "", string.punctuation))

    # remove extra whitespace
    s = re.sub(r"\s+", " ", s).strip()

    # tokenize
    tokens = word_tokenize(s)

    stop = set(stopwords.words("english"))
    stop = {w for w in stop if w not in _SPAM_STOPWORD_EXCEPTIONS}

    # remove stopwords + very short tokens
    tokens = [t for t in tokens if t not in stop and len(t) > 1]

    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens]

    return " ".join(tokens)


def extract_features(text: str) -> Dict[str, float]:
    """
    Extract simple numeric/boolean features from the raw (un-cleaned) message.
    These are meant for analysis/interpretability; the baseline model uses TF-IDF.
    """
    if text is None:
        text = ""

    s = str(text)
    total_chars = len(s)
    words = re.findall(r"\b\w+\b", s)
    word_count = len(words)

    uppercase_letters = sum(1 for ch in s if ch.isalpha() and ch.isupper())
    alpha_letters = sum(1 for ch in s if ch.isalpha())
    uppercase_ratio = (uppercase_letters / alpha_letters) if alpha_letters else 0.0

    digits = len(_DIGIT_RE.findall(s))
    digit_ratio = (digits / total_chars) if total_chars else 0.0

    exclamation_count = s.count("!")
    question_count = s.count("?")

    has_currency = 1.0 if _CURRENCY_RE.search(s) else 0.0
    has_url = 1.0 if _URL_RE.search(s) else 0.0
    has_phone = 1.0 if _PHONE_RE.search(s) else 0.0

    return {
        "message_length": float(total_chars),
        "word_count": float(word_count),
        "uppercase_ratio": float(uppercase_ratio),
        "exclamation_count": float(exclamation_count),
        "question_count": float(question_count),
        "digit_ratio": float(digit_ratio),
        "has_currency": float(has_currency),
        "has_url": float(has_url),
        "has_phone": float(has_phone),
    }


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cleaning + feature extraction to the full dataset.
    Expects columns: label, message
    Returns a new DataFrame with:
    - message_clean
    - engineered feature columns
    """
    if "message" not in df.columns:
        raise ValueError("Expected a 'message' column in the dataset.")

    out = df.copy()
    out["message_clean"] = out["message"].astype(str).apply(clean_text)

    feats = out["message"].astype(str).apply(extract_features)
    feats_df = pd.DataFrame(list(feats))
    out = pd.concat([out.reset_index(drop=True), feats_df.reset_index(drop=True)], axis=1)

    return out

