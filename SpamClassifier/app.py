from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import pandas as pd
import streamlit as st

# Allow running as: `streamlit run app.py`
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import load_model, predict_message


MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


@st.cache_resource
def _load_artifacts_cached():
    return load_model(models_dir=MODELS_DIR)


def _read_best_metrics(metrics_path: str) -> Dict[str, str]:
    if not os.path.exists(metrics_path):
        return {}
    out: Dict[str, str] = {}
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    return out


def _load_dataset_stats() -> Dict[str, int]:
    csv_path = os.path.join(DATA_DIR, "spam.csv")
    if not os.path.exists(csv_path):
        return {"ham": 0, "spam": 0, "total": 0}
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        return {"ham": 0, "spam": 0, "total": len(df)}
    labels = df["label"].astype(str).str.lower().value_counts()
    ham = int(labels.get("ham", 0))
    spam = int(labels.get("spam", 0))
    return {"ham": ham, "spam": spam, "total": ham + spam}


def _inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: #0a0b12;
        }

        .rp-card {
            background: #111422;
            border: 1px solid rgba(124,58,237,0.25);
            border-radius: 16px;
            padding: 18px 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        }

        .rp-title {
            font-size: 34px;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: #ffffff;
        }

        .rp-subtitle {
            margin-top: 6px;
            color: rgba(255,255,255,0.72);
            font-size: 14px;
        }

        .rp-pill {
            display: inline-block;
            padding: 6px 12px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.02em;
        }

        .pill-high { background: rgba(239,68,68,0.18); color: #ef4444; border: 1px solid rgba(239,68,68,0.35); }
        .pill-med  { background: rgba(245,158,11,0.18); color: #f59e0b; border: 1px solid rgba(245,158,11,0.35); }
        .pill-low  { background: rgba(234,179,8,0.18);  color: #eab308; border: 1px solid rgba(234,179,8,0.35); }

        .rp-ok {
            background: rgba(16,185,129,0.10);
            border: 1px solid rgba(16,185,129,0.35);
            border-radius: 16px;
            padding: 16px;
        }
        .rp-bad {
            background: rgba(239,68,68,0.10);
            border: 1px solid rgba(239,68,68,0.35);
            border-radius: 16px;
            padding: 16px;
        }

        .rp-muted { color: rgba(255,255,255,0.68); }

        .stButton > button {
            border-radius: 12px !important;
            border: 1px solid rgba(124,58,237,0.35) !important;
        }

        div[data-testid="stMetric"] {
            background: #111422;
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 10px 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _risk_badge(risk_level: str) -> str:
    risk = (risk_level or "").strip().lower()
    if risk == "high":
        return '<span class="rp-pill pill-high">HIGH RISK</span>'
    if risk == "medium":
        return '<span class="rp-pill pill-med">MEDIUM RISK</span>'
    return '<span class="rp-pill pill-low">LOW RISK</span>'


def _example_spam() -> str:
    return "URGENT: Your account will be suspended! Verify immediately at www.secure-alerts.com to avoid blockage."


def _example_ham() -> str:
    return "Hey, are we still meeting at 3pm tomorrow? Let me know if you need anything."


def _ensure_session_state():
    st.session_state.setdefault("messages_analyzed", 0)
    st.session_state.setdefault("spam_detected", 0)
    st.session_state.setdefault("message_text", "")


def _analyze_single(message: str, model, vectorizer) -> Optional[Dict[str, object]]:
    msg = (message or "").strip()
    if not msg:
        return None
    result = predict_message(msg, model, vectorizer)
    st.session_state["messages_analyzed"] += 1
    if result["prediction"] == "SPAM":
        st.session_state["spam_detected"] += 1
    return result


def main():
    st.set_page_config(
        page_title="Spamo ",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    _inject_css()
    _ensure_session_state()

    # Header
    st.markdown(
        """
        <div class="rp-card">
          <div style="display:flex; align-items:center; gap:12px;">
            <div style="font-size:34px;">🛡️</div>
            <div>
              <div class="rp-title">Spam Message Classifier</div>
              <div class="rp-subtitle">AI-powered spam detection using Machine Learning</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    stats = _load_dataset_stats()
    best_metrics_path = os.path.join(MODELS_DIR, "best_model_metrics.txt")
    best_metrics = _read_best_metrics(best_metrics_path)
    model_acc = best_metrics.get("Accuracy", "—")

    c1, c2, c3 = st.columns(3)
    c1.metric(" Model Accuracy", model_acc)
    c2.metric(" Messages Analyzed", st.session_state["messages_analyzed"])
    c3.metric(" Spam Detected", st.session_state["spam_detected"])

    st.write("")

    # Load model
    model = vectorizer = None
    load_error = None
    try:
        model, vectorizer = _load_artifacts_cached()
    except Exception as e:
        load_error = str(e)

    left, right = st.columns([0.60, 0.40], gap="large")

    with left:
        st.markdown('<div class="rp-card"><h3 style="margin:0;">Enter Message to Analyze</h3></div>', unsafe_allow_html=True)
        st.write("")

        if load_error:
            st.error(
                "Model not found yet. Run training first:\n\n"
                "`python src/train.py`\n\n"
                f"Details: {load_error}"
            )

        msg = st.text_area(
            "Message",
            value=st.session_state["message_text"],
            placeholder="Paste your email or SMS message here...",
            height=200,
            max_chars=1000,
            label_visibility="collapsed",
        )
        st.session_state["message_text"] = msg

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Try Spam Example", width="stretch"):
                st.session_state["message_text"] = _example_spam()
                st.rerun()
        with b2:
            if st.button("Try Ham Example", width="stretch"):
                st.session_state["message_text"] = _example_ham()
                st.rerun()

        st.caption(f"Characters: {len(msg)} / 1000")

        analyze = st.button("🔍 Analyze Message", type="primary", width="stretch", disabled=bool(load_error))

        if analyze and model is not None and vectorizer is not None:
            result = _analyze_single(msg, model, vectorizer)
            if result is None:
                st.warning("Please enter a message to analyze.")
            else:
                pred = result["prediction"]
                conf = float(result["confidence"])
                spam_p = float(result["spam_probability"])
                ham_p = float(result["ham_probability"])
                risk = str(result["risk_level"])
                reasons = list(result.get("reasons", []))

                st.write("")
                if pred == "SPAM":
                    st.markdown(
                        f"""
                        <div class="rp-bad">
                          <div style="display:flex; align-items:center; justify-content:space-between;">
                            <div style="font-size:20px; font-weight:800; color:#ef4444;">🚨 SPAM DETECTED</div>
                            <div>{_risk_badge(risk)}</div>
                          </div>
                          <div class="rp-muted" style="margin-top:8px;">Spam Confidence</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(spam_p, 0.0), 1.0))
                    st.write(f"**Confidence:** {conf:.1f}%  |  **Spam:** {spam_p:.3f}  |  **Ham:** {ham_p:.3f}")

                    st.write("")
                    st.markdown("**Why is this spam?**")
                    if reasons:
                        for r in reasons:
                            st.write(f"- ⚠️ {r}")
                    else:
                        st.write("- ⚠️ Detected spam-like patterns in the message.")
                else:
                    st.markdown(
                        f"""
                        <div class="rp-ok">
                          <div style="font-size:20px; font-weight:800; color:#10b981;">✅ SAFE MESSAGE</div>
                          <div class="rp-muted" style="margin-top:8px;">Ham Confidence</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(max(ham_p, 0.0), 1.0))
                    st.write(f"**Confidence:** {conf:.1f}%  |  **Ham:** {ham_p:.3f}  |  **Spam:** {spam_p:.3f}")
                    st.caption("Message appears safe.")

    with right:
        st.markdown('<div class="rp-card"><h3 style="margin:0;">Model Information</h3></div>', unsafe_allow_html=True)
        st.write("")

        algo = best_metrics.get("Model", "Support Vector Machine")
        st.write(f"**Algorithm:** {algo}")
        st.write(f"**Training samples:** {stats['total']:,} messages")
        if best_metrics:
            st.write(f"**Test accuracy:** {best_metrics.get('Accuracy', '—')}")
            st.write(f"**Precision:** {best_metrics.get('Precision', '—')}")
            st.write(f"**Recall:** {best_metrics.get('Recall', '—')}")
            st.write(f"**F1 Score:** {best_metrics.get('F1', '—')}")
        else:
            st.caption("Train the model to populate metrics.")

        st.write("")
        st.markdown('<div class="rp-card"><h3 style="margin:0;">Common Spam Signals</h3></div>', unsafe_allow_html=True)
        st.write("")
        st.write("🔴 Prize/Winner claims")
        st.write("🔴 Urgent action required")
        st.write("🔴 Free offers/deals")
        st.write("🔴 Click here/Visit link")
        st.write("🔴 Bank/Account alerts")
        st.write("🔴 Excessive CAPS")
        st.write("🔴 Currency symbols")
        st.write("🔴 Phone numbers")

        st.write("")
        st.markdown('<div class="rp-card"><h3 style="margin:0;">Dataset Statistics</h3></div>', unsafe_allow_html=True)
        st.write("")
        dist = pd.DataFrame(
            {"label": ["HAM", "SPAM"], "count": [stats["ham"], stats["spam"]]}
        )
        # donut chart via matplotlib (small and stable)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 4))
        colors = ["#10b981", "#ef4444"]
        wedges, _ = ax.pie(
            dist["count"],
            colors=colors,
            startangle=90,
            wedgeprops=dict(width=0.45),
        )
        ax.set_title("Ham vs Spam")
        ax.legend(wedges, dist["label"], loc="center left", bbox_to_anchor=(1, 0.5))
        st.pyplot(fig, width="stretch")

    st.write("")
    tab1, tab2, tab3 = st.tabs(["Batch Analysis", "Model Performance", "About"])

    with tab1:
        st.markdown("### Batch Analysis")
        st.caption("Upload a CSV file with a `message` column to classify all messages at once.")
        up = st.file_uploader("Upload CSV", type=["csv"])

        if up is not None:
            try:
                df = pd.read_csv(up)
            except Exception:
                st.error("Could not read the uploaded CSV. Please upload a valid CSV file.")
                df = None

            if df is not None:
                if "message" not in df.columns:
                    st.error("CSV must contain a `message` column.")
                elif load_error:
                    st.warning("Train the model first with `python src/train.py`.")
                else:
                    st.write(f"Loaded **{len(df):,}** rows.")
                    if st.button("Analyze Uploaded Messages", type="primary"):
                        preds = []
                        for m in df["message"].astype(str).tolist():
                            res = predict_message(m, model, vectorizer)
                            preds.append(res)

                        out_df = df.copy()
                        out_df["Prediction"] = [p["prediction"] for p in preds]
                        out_df["Confidence"] = [round(float(p["confidence"]), 1) for p in preds]
                        out_df["Risk Level"] = [p["risk_level"] for p in preds]

                        def _row_color(row):
                            if row["Prediction"] == "SPAM":
                                return ["background-color: rgba(239,68,68,0.10)"] * len(row)
                            return ["background-color: rgba(16,185,129,0.10)"] * len(row)

                        st.dataframe(out_df.style.apply(_row_color, axis=1), width="stretch")

                        csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download Results as CSV",
                            data=csv_bytes,
                            file_name="spam_predictions.csv",
                            mime="text/csv",
                        )

    with tab2:
        st.markdown("### Model Performance")
        st.caption("These charts are generated when you run `python src/train.py`.")

        cm = os.path.join(MODELS_DIR, "confusion_matrix.png")
        roc = os.path.join(MODELS_DIR, "roc_curve.png")
        fi = os.path.join(MODELS_DIR, "feature_importance.png")
        mc = os.path.join(MODELS_DIR, "model_comparison.png")

        cols = st.columns(2)
        with cols[0]:
            if os.path.exists(cm):
                st.image(cm, caption="Confusion Matrix", width="stretch")
            else:
                st.info("Confusion matrix not found yet.")
        with cols[1]:
            if os.path.exists(roc):
                st.image(roc, caption="ROC Curve", width="stretch")
            else:
                st.info("ROC curve not found yet.")

        cols2 = st.columns(2)
        with cols2[0]:
            if os.path.exists(fi):
                st.image(fi, caption="Feature Importance (Top terms)", width="stretch")
            else:
                st.info("Feature importance chart not found yet.")
        with cols2[1]:
            if os.path.exists(mc):
                st.image(mc, caption="Model Comparison", width="stretch")
            else:
                st.info("Model comparison chart not found yet.")

    with tab3:
        st.markdown("### About")
        st.write(
            """
This app classifies email/SMS messages as **SPAM** or **HAM** (not spam).

**How it works**
- Step 1: Text preprocessing (cleaning, tokenization, stopword removal, stemming)
- Step 2: TF-IDF vectorization (unigrams + bigrams)
- Step 3: Classification with a trained ML model (best of 4 models)
- Step 4: Confidence scoring + interpretable spam indicators

**Tech stack**
- Python, Scikit-learn, NLTK
- Pandas/NumPy for data handling
- Matplotlib/Seaborn for evaluation charts
- Streamlit for the UI

**Dataset**
- SMS Spam Collection (UCI / tutorial mirror). If download is unavailable, a realistic fallback dataset is included.
"""
        )


if __name__ == "__main__":
    main()

