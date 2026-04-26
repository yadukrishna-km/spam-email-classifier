from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Tuple

import joblib
import numpy as np

# Allow importing when other scripts run `python src/*.py`
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.preprocess import clean_text, extract_features


def load_model(models_dir: str = "models"):
    """
    Load the trained classifier and TF-IDF vectorizer from disk.
    Returns (model, vectorizer).
    """
    model_path = os.path.join(models_dir, "spam_classifier.pkl")
    vec_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        raise FileNotFoundError(
            "Model artifacts not found. Please run `python src/train.py` first."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


_REASONS_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("Prize/winner claim detected", re.compile(r"\b(prize|win|winner|won|lottery|congratulations)\b", re.I)),
    ("Urgent action language detected", re.compile(r"\b(urgent|immediately|act now|final notice|alert)\b", re.I)),
    ("Free/discount/offer language detected", re.compile(r"\b(free|discount|offer|deal|limited time)\b", re.I)),
    ("Link/click prompt detected", re.compile(r"\b(click here|visit|link|http|www)\b", re.I)),
    ("Bank/account verification theme detected", re.compile(r"\b(bank|account|verify|kyc|suspend|blocked|password)\b", re.I)),
]

_CURRENCY_RE = re.compile(r"[₹$£€]")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_PHONE_RE = re.compile(r"(\+?\d{1,3}[\s\-]?)?(\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}\b")


def get_spam_reasons(message: str) -> List[str]:
    """
    Heuristic explanations to help users understand why a message might be spam.
    """
    reasons: List[str] = []
    s = "" if message is None else str(message)

    for label, pat in _REASONS_PATTERNS:
        if pat.search(s):
            reasons.append(label)

    feats = extract_features(s)
    if feats["uppercase_ratio"] > 0.30:
        reasons.append("Excessive CAPITAL letters detected")
    if feats["has_currency"] > 0:
        reasons.append("Currency symbol detected (₹/$/£/€)")
    if feats["has_phone"] > 0 or _PHONE_RE.search(s):
        reasons.append("Phone number detected")
    if feats["has_url"] > 0 or _URL_RE.search(s):
        reasons.append("URL/link detected")

    # very short, very punchy messages with exclamation can be suspicious
    if feats["word_count"] <= 4 and feats["exclamation_count"] >= 1:
        reasons.append("Very short message with strong callout punctuation")

    return reasons


def _risk_level(spam_probability: float) -> str:
    if spam_probability >= 0.80:
        return "High"
    if spam_probability >= 0.50:
        return "Medium"
    return "Low"


def predict_message(message: str, model, vectorizer) -> Dict[str, object]:
    """
    Predict spam/ham for a single message.

    Returns:
      {
        prediction: "SPAM" or "HAM",
        confidence: float (0-100),
        spam_probability: float (0-1),
        ham_probability: float (0-1),
        risk_level: "High" / "Medium" / "Low",
        reasons: [..]
      }
    """
    raw = "" if message is None else str(message)
    cleaned = clean_text(raw)
    X = vectorizer.transform([cleaned])

    pred = int(model.predict(X)[0])  # 0=ham, 1=spam

    spam_prob = None
    ham_prob = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        ham_prob = float(proba[0])
        spam_prob = float(proba[1])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        # squash to (0,1) via sigmoid for an approximate probability
        spam_prob = float(1.0 / (1.0 + np.exp(-score)))
        ham_prob = float(1.0 - spam_prob)
    else:
        # last resort: treat predicted class as full confidence
        spam_prob = 1.0 if pred == 1 else 0.0
        ham_prob = 1.0 - spam_prob

    prediction_label = "SPAM" if pred == 1 else "HAM"
    confidence = max(spam_prob, ham_prob) * 100.0

    return {
        "prediction": prediction_label,
        "confidence": float(confidence),
        "spam_probability": float(spam_prob),
        "ham_probability": float(ham_prob),
        "risk_level": _risk_level(float(spam_prob)),
        "reasons": get_spam_reasons(raw),
    }

