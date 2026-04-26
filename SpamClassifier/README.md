# 🛡️ Spam Message Classifier (Email/SMS)

Professional ML-powered spam detection system built with **Python 3.11+**, **Scikit-learn**, **NLTK**, and a beautiful **Streamlit** UI.

You paste/type a message → the system predicts **SPAM** or **HAM** with a confidence score and interpretable “spam reasons”.

---

## Quick Start

### 1) Create & activate a virtual environment (recommended)

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```bash
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

**If you are on Python 3.12+ (your error: pandas/scikit-learn build failures), use:**

```bash
pip install -r requirements-py312.txt
```

### 3) Train the model (creates `models/` artifacts)

From the `SpamClassifier/` folder:

```bash
python src/train.py
```

This will:
- Load `data/spam.csv` (and attempt to download the famous dataset if missing)
- Preprocess text with NLTK
- Train and compare **4 models**
- Select the best model by **F1 score**
- Save the best model + TF-IDF vectorizer into `models/`
- Save charts into `models/`:
  - `confusion_matrix.png`
  - `roc_curve.png`
  - `feature_importance.png`
  - `model_comparison.png`

### 4) Run the web app

```bash
streamlit run app.py
```

Open the URL shown in your terminal (typically `http://localhost:8501`).

---

## Project Structure

```
SpamClassifier/
  data/
    spam.csv
    processed/
      X_train.pkl
      X_test.pkl
      y_train.pkl
      y_test.pkl
  models/
    spam_classifier.pkl
    tfidf_vectorizer.pkl
    confusion_matrix.png
    roc_curve.png
    feature_importance.png
    model_comparison.png
  notebooks/
    spam_analysis.ipynb
  src/
    preprocess.py
    train.py
    predict.py
    evaluate.py
  app.py
  requirements.txt
  README.md
```

---

## How It Works (Pipeline)

**1) Text preprocessing**
- Lowercasing
- URL / email / phone removal
- Tokenization
- Stopword removal (keeps spam-indicator words like “free”, “win”, “urgent”)
- Stemming

**2) Vectorization**
- TF-IDF with unigrams + bigrams (max 5000 features)

**3) Model training**
The training script compares:
- Multinomial Naive Bayes
- Logistic Regression
- SVM (calibrated to output probabilities)
- Random Forest

**4) Evaluation**
The system saves professional evaluation plots and a classification report.

---

## Model Performance

After running training, you’ll see a printed table like:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| SVM | ~98% | ~98% | ~96% | ~97% |
| Logistic Regression | ... | ... | ... | ... |
| Naive Bayes | ... | ... | ... | ... |
| Random Forest | ... | ... | ... | ... |

Exact values depend on the dataset available at training time.

---

## Tech Stack

- **Python 3.11+**
- **Scikit-learn**
- **NLTK**
- **Pandas / NumPy**
- **Matplotlib / Seaborn**
- **Streamlit**
- **Joblib**

