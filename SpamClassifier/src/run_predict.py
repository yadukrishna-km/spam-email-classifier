"""
Small CLI utility to test predictions quickly.

Usage (from SpamClassifier/):
  python src/run_predict.py "your message here"
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.predict import load_model, predict_message  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print("Please provide a message. Example:")
        print('  python src/run_predict.py "URGENT: claim your prize now!"')
        return 1

    message = " ".join(sys.argv[1:])
    model, vectorizer = load_model(models_dir=os.path.join(_ROOT, "models"))
    res = predict_message(message, model, vectorizer)

    print("Prediction:", res["prediction"])
    print("Confidence:", f'{res["confidence"]:.1f}%')
    print("Spam probability:", f'{res["spam_probability"]:.3f}')
    print("Ham probability:", f'{res["ham_probability"]:.3f}')
    print("Risk level:", res["risk_level"])
    if res["reasons"]:
        print("Reasons:")
        for r in res["reasons"]:
            print(" -", r)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

