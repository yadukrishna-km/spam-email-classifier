from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple

# Allow running as: `python src/train.py` from anywhere
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from src.evaluate import full_evaluation
from src.preprocess import preprocess_dataset


DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


@dataclass
class TrainArtifacts:
    model: object
    vectorizer: TfidfVectorizer
    results_df: pd.DataFrame
    best_model_name: str


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _project_root() -> str:
    # src/train.py -> project root
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _data_paths() -> Tuple[str, str]:
    root = _project_root()
    data_dir = os.path.join(root, "data")
    csv_path = os.path.join(data_dir, "spam.csv")
    return data_dir, csv_path


def _download_dataset_tsv_to_csv(csv_path: str) -> bool:
    """
    Attempt to download the SMS Spam Collection TSV and convert to the required CSV schema.
    Returns True if downloaded successfully, else False.
    """
    try:
        df = pd.read_csv(DATA_URL, sep="\t", header=None, names=["label", "message"])
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        df = df[df["label"].isin(["spam", "ham"])].copy()
        df.to_csv(csv_path, index=False, encoding="utf-8")
        return True
    except Exception:
        return False


def load_or_create_dataset() -> pd.DataFrame:
    """
    Load `data/spam.csv`. If missing, try downloading from the provided URL.
    If download fails, rely on the shipped fallback `data/spam.csv` (already in repo).
    """
    data_dir, csv_path = _data_paths()
    _ensure_dir(data_dir)

    if not os.path.exists(csv_path):
        ok = _download_dataset_tsv_to_csv(csv_path)
        if not ok:
            raise FileNotFoundError(
                "Dataset not found and download failed. Please ensure `data/spam.csv` exists."
            )

    df = pd.read_csv(csv_path)
    if "label" not in df.columns or "message" not in df.columns:
        raise ValueError("Dataset must contain columns: label, message")

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["spam", "ham"])].copy()
    df["message"] = df["message"].astype(str)
    return df


def _split_and_save_processed(
    X_train, X_test, y_train, y_test, processed_dir: str
) -> None:
    _ensure_dir(processed_dir)
    joblib.dump(X_train, os.path.join(processed_dir, "X_train.pkl"))
    joblib.dump(X_test, os.path.join(processed_dir, "X_test.pkl"))
    joblib.dump(y_train, os.path.join(processed_dir, "y_train.pkl"))
    joblib.dump(y_test, os.path.join(processed_dir, "y_test.pkl"))


def _metrics(y_true, y_pred) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1)
    return {"Accuracy": acc, "Precision": float(p), "Recall": float(r), "F1": float(f1)}


def train_and_compare(df: pd.DataFrame) -> TrainArtifacts:
    """
    Train and compare:
      1) Multinomial Naive Bayes
      2) Logistic Regression
      3) SVM (LinearSVC calibrated for probabilities)
      4) Random Forest
    """
    processed = preprocess_dataset(df)

    y = (processed["label"] == "spam").astype(int).values
    X_text = processed["message_clean"].fillna("").astype(str).values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # TF-IDF settings as requested
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # On tiny fallback datasets, tree models often overfit and look "perfect" on small test sets.
    # Prefer linear text models for more realistic behavior unless the dataset is reasonably large.
    prefer_linear = len(df) < 500

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000, n_jobs=None),
        "SVM": CalibratedClassifierCV(LinearSVC(dual="auto"), method="sigmoid", cv=3),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=None,
            class_weight="balanced_subsample",
        ),
    }

    rows = []
    trained_models = {}

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        m = _metrics(y_test, y_pred)
        rows.append({"Model": name, **m})
        trained_models[name] = clf

    results_df = pd.DataFrame(rows).reset_index(drop=True)

    # Select best model: primarily by F1.
    # On the tiny fallback dataset, prefer linear text models (SVM/LogReg/NB) to avoid
    # misleading "perfect" scores from overfitting tree ensembles on very small test sets.
    results_df = results_df.sort_values(by=["F1", "Accuracy"], ascending=False).reset_index(drop=True)
    if prefer_linear:
        linear_order = ["SVM", "Logistic Regression", "Naive Bayes"]
        candidates = results_df[results_df["Model"].isin(linear_order)].copy()
        candidates = candidates.sort_values(by=["F1", "Accuracy"], ascending=False).reset_index(drop=True)
        best_f1 = float(candidates.iloc[0]["F1"])
        tied = candidates[candidates["F1"] == best_f1].copy()
        tied["rank"] = tied["Model"].apply(lambda m: linear_order.index(m))
        tied = tied.sort_values(by=["rank", "Accuracy"], ascending=[True, False]).reset_index(drop=True)
        best_model_name = str(tied.iloc[0]["Model"])
    else:
        best_model_name = str(results_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]

    # persist processed splits for reproducibility
    root = _project_root()
    processed_dir = os.path.join(root, "data", "processed")
    _split_and_save_processed(X_train, X_test, y_train, y_test, processed_dir)

    # run evaluation artifacts for the best model + model comparison chart
    models_dir = os.path.join(root, "models")
    full_evaluation(
        best_model,
        X_test,
        y_test,
        vectorizer=vectorizer,
        output_dir=models_dir,
        results_df=results_df,
        model_name=best_model_name,
    )

    return TrainArtifacts(
        model=best_model,
        vectorizer=vectorizer,
        results_df=results_df,
        best_model_name=best_model_name,
    )


def _print_results_table(results_df: pd.DataFrame, best_name: str) -> None:
    df = results_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1"]:
        df[col] = (df[col] * 100).map(lambda x: f"{x:5.1f}%")

    print("\nTraining results:")
    print(df.to_string(index=False))
    print(f"\nBest Model: {best_name}\n")


def main() -> int:
    root = _project_root()
    os.chdir(root)

    print("Loading dataset...")
    df = load_or_create_dataset()
    print(f"Loaded {len(df):,} messages.")

    print("Training and comparing models...")
    artifacts = train_and_compare(df)

    # save best model + vectorizer
    models_dir = os.path.join(root, "models")
    _ensure_dir(models_dir)
    joblib.dump(artifacts.model, os.path.join(models_dir, "spam_classifier.pkl"))
    joblib.dump(artifacts.vectorizer, os.path.join(models_dir, "tfidf_vectorizer.pkl"))

    _print_results_table(artifacts.results_df, artifacts.best_model_name)
    print(f"Saved model to: {os.path.join(models_dir, 'spam_classifier.pkl')}")
    print(f"Saved vectorizer to: {os.path.join(models_dir, 'tfidf_vectorizer.pkl')}")
    print("Saved evaluation artifacts to models/ (confusion matrix, ROC, feature importance, comparison chart).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

