from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_confusion_matrix(
    y_true,
    y_pred,
    output_path: str,
    title: str = "Spam Classifier Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["HAM", "SPAM"],
        yticklabels=["HAM", "SPAM"],
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_roc_curve(
    y_true,
    y_score,
    output_path: str,
    title: str = "ROC Curve (Spam vs Ham)",
) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, estimator_name="Classifier").plot()
    plt.title(f"{title}  |  AUC = {roc_auc:.3f}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return float(roc_auc)


def save_feature_importance(
    model,
    vectorizer,
    output_path: str,
    top_n: int = 20,
    title: str = "Top Spam-Indicating Words",
) -> None:
    """
    Save a bar chart of top spam-indicating terms.
    Works for:
    - Linear models with coef_
    - MultinomialNB with feature_log_prob_
    """
    feature_names = np.array(vectorizer.get_feature_names_out())

    scores = None
    if hasattr(model, "coef_"):
        coef = getattr(model, "coef_")
        coef = np.asarray(coef).ravel()
        scores = coef
    elif hasattr(model, "feature_log_prob_"):
        logp = np.asarray(getattr(model, "feature_log_prob_"))
        # class 1 (spam) log prob difference vs class 0 (ham)
        if logp.shape[0] >= 2:
            scores = logp[1] - logp[0]

    if scores is None:
        # If the model doesn't expose per-feature weights, skip gracefully.
        plt.figure(figsize=(8, 4))
        plt.text(
            0.5,
            0.5,
            "Feature importance not available for this model.",
            ha="center",
            va="center",
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        plt.close()
        return

    top_idx = np.argsort(scores)[-top_n:][::-1]
    top_terms = feature_names[top_idx]
    top_scores = scores[top_idx]

    plt.figure(figsize=(9, 6))
    sns.barplot(x=top_scores, y=top_terms, orient="h", palette="mako")
    plt.title(title)
    plt.xlabel("Importance (higher = more SPAM)")
    plt.ylabel("Term")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_model_comparison(
    results_df: pd.DataFrame,
    output_path: str,
    title: str = "Model Comparison",
) -> None:
    """
    Expects columns: Model, Accuracy, Precision, Recall, F1 (as 0-1 floats).
    """
    df = results_df.copy()
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    melted = df.melt(id_vars=["Model"], value_vars=metrics, var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1.0)
    plt.title(title)
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def full_evaluation(
    model,
    X_test,
    y_test,
    *,
    vectorizer=None,
    output_dir: str = "models",
    results_df: Optional[pd.DataFrame] = None,
    model_name: str = "Best Model",
) -> Dict[str, str]:
    """
    Generate and save evaluation artifacts.

    Saves in output_dir:
    - confusion_matrix.png
    - roc_curve.png (if probability/score available)
    - feature_importance.png (if vectorizer + supported model)
    - model_comparison.png (if results_df provided)

    Returns a dict of artifact paths created.
    """
    _ensure_dir(output_dir)
    artifact_paths: Dict[str, str] = {}

    y_pred = model.predict(X_test)

    # 1) Classification report (returned as text; also saved)
    report = classification_report(y_test, y_pred, target_names=["HAM", "SPAM"])
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"{model_name}\n\n")
        f.write(report)
    artifact_paths["classification_report"] = report_path

    # 2) Confusion matrix
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    save_confusion_matrix(y_test, y_pred, cm_path)
    artifact_paths["confusion_matrix"] = cm_path

    # 3) ROC curve
    roc_path = os.path.join(output_dir, "roc_curve.png")
    y_score = None
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        # Convert decision scores to a 0-1 range for ROC plotting
        scores = model.decision_function(X_test)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        y_score = scores
    if y_score is not None:
        save_roc_curve(y_test, y_score, roc_path)
        artifact_paths["roc_curve"] = roc_path

    # 4) Feature importance
    fi_path = os.path.join(output_dir, "feature_importance.png")
    if vectorizer is not None:
        save_feature_importance(model, vectorizer, fi_path)
        artifact_paths["feature_importance"] = fi_path

    # 5) Model comparison chart
    if results_df is not None and not results_df.empty:
        mc_path = os.path.join(output_dir, "model_comparison.png")
        save_model_comparison(results_df, mc_path)
        artifact_paths["model_comparison"] = mc_path

    # Save a small metrics JSON-ish text file for easy reading in the app
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary", pos_label=1)
    acc = float((y_pred == y_test).mean())
    metrics_path = os.path.join(output_dir, "best_model_metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {float(p):.4f}\n")
        f.write(f"Recall: {float(r):.4f}\n")
        f.write(f"F1: {float(f1):.4f}\n")
    artifact_paths["best_model_metrics"] = metrics_path

    return artifact_paths

