"""
Stage 2 — Document classification.

TF-IDF features + three classic classifiers are compared:
    Multinomial Naive Bayes  vs  Logistic Regression  vs  Linear SVM
Train  = documents written with templates 0-2
Test   = documents written with the HELD-OUT template 3 (unseen wording)

The best model (by macro-F1) is saved to models/doc_classifier.joblib.

Usage:  python src/classifier.py
"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from templates import DOC_TYPES

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "synthetic" / "docs.csv"
MODEL_PATH = ROOT / "models" / "doc_classifier.joblib"
REPORTS = ROOT / "reports"


def make_vectorizer():
    # lowercase word uni+bi-grams; numbers are replaced so IDs/amounts don't become features
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")


MODELS = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=2000, C=10),
    "Linear SVM": LinearSVC(C=1.0),
}


def train_and_compare():
    df = pd.read_csv(DATA)
    train, test = df[df.split == "train"], df[df.split == "test"]
    print(f"train docs: {len(train)}   test docs (held-out template): {len(test)}\n")

    results, best = [], None
    for name, clf in MODELS.items():
        pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", clf)])
        pipe.fit(train.text, train.doc_type)
        pred = pipe.predict(test.text)
        acc, f1 = accuracy_score(test.doc_type, pred), f1_score(test.doc_type, pred, average="macro")
        results.append({"model": name, "accuracy": round(acc, 4), "macro_f1": round(f1, 4)})
        print(f"{name:<20} accuracy={acc:.4f}  macro-F1={f1:.4f}")
        if best is None or f1 > best[1]:
            best = (name, f1, pipe, pred)

    name, f1, pipe, pred = best
    print(f"\nBest model: {name}\n")
    print(classification_report(test.doc_type, pred, labels=DOC_TYPES, digits=3))

    REPORTS.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    deploy = pipe
    if not hasattr(pipe.named_steps["clf"], "predict_proba"):
        # SVMs give scores, not probabilities -> calibrate so the UI can show a confidence
        from sklearn.base import clone
        from sklearn.calibration import CalibratedClassifierCV
        deploy = Pipeline([("tfidf", make_vectorizer()),
                           ("clf", CalibratedClassifierCV(clone(MODELS[name]), cv=5))])
        deploy.fit(train.text, train.doc_type)
    joblib.dump({"name": name, "pipeline": deploy}, MODEL_PATH)

    cm = confusion_matrix(test.doc_type, pred, labels=DOC_TYPES)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=DOC_TYPES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Document classification - {name}\n(held-out template)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=150)

    # top words per class (interpretability, nice for the report)
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    top = {}
    if hasattr(clf, "coef_"):
        vocab = np.array(vec.get_feature_names_out())
        for i, cls in enumerate(clf.classes_):
            top[cls] = vocab[np.argsort(clf.coef_[i])[-8:][::-1]].tolist()

    out = {"results": results, "best": name, "report": classification_report(
        test.doc_type, pred, labels=DOC_TYPES, output_dict=True), "top_features": top}
    (REPORTS / "classification.json").write_text(json.dumps(out, indent=2))
    print(f"saved model -> {MODEL_PATH}\nsaved confusion matrix -> {REPORTS / 'confusion_matrix.png'}")
    return out


def learning_curve(sizes=(2, 5, 10, 20, 50, 100, None), repeats=5):
    """Accuracy on the held-out template vs. number of training docs per class."""
    from sklearn.base import clone
    df = pd.read_csv(DATA)
    train, test = df[df.split == "train"], df[df.split == "test"]
    rows = []
    for n in sizes:
        for name, clf in MODELS.items():
            scores = []
            for seed in range(repeats if n else 1):
                sub = train if n is None else train.groupby("doc_type", group_keys=False).apply(
                    lambda g: g.sample(min(n, len(g)), random_state=seed))
                pipe = Pipeline([("tfidf", make_vectorizer()), ("clf", clone(clf))])
                if n is not None and n < 5:  # min_df=2 needs a few docs
                    pipe.set_params(tfidf__min_df=1)
                pipe.fit(sub.text, sub.doc_type)
                scores.append(f1_score(test.doc_type, pipe.predict(test.text), average="macro"))
            label = n if n else int(train.doc_type.value_counts().min())
            rows.append({"per_class": label, "model": name, "macro_f1": float(np.mean(scores))})
    lc = pd.DataFrame(rows)
    print("\nLearning curve (macro-F1 on held-out template):")
    print(lc.pivot(index="per_class", columns="model", values="macro_f1").round(3).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, g in lc.groupby("model"):
        ax.plot(g.per_class, g.macro_f1, marker="o", label=name)
    ax.set_xscale("log")
    ax.set_xlabel("training documents per class (log scale)")
    ax.set_ylabel("macro-F1 (held-out template)")
    ax.set_title("Learning curve: TF-IDF + classic classifiers")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "learning_curve.png", dpi=150)
    lc.to_csv(REPORTS / "learning_curve.csv", index=False)
    return lc


BERT_DIR = ROOT / "models" / "distilbert"


def bert_available():
    if not (BERT_DIR / "config.json").exists():
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


class BertClassifier:
    """Fine-tuned DistilBERT (trained on Colab with colab/train_distilbert.py). CPU inference is fine."""

    def __init__(self, path=BERT_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.name = "DistilBERT (fine-tuned)"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, text):
        enc = self.tok(text, truncation=True, max_length=256, return_tensors="pt")
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(**enc).logits[0], -1)
        i = int(p.argmax())
        return self.model.config.id2label[i], float(p[i])


class DocClassifier:
    """Thin wrapper used by the pipeline / app."""

    def __init__(self, path=MODEL_PATH):
        obj = joblib.load(path)
        self.name, self.pipe = obj["name"], obj["pipeline"]

    def predict(self, text):
        clf = self.pipe.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            p = self.pipe.predict_proba([text])[0]
        else:  # LinearSVC: softmax over decision scores as a confidence proxy
            s = self.pipe.decision_function([text])[0]
            p = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
        i = int(np.argmax(p))
        return clf.classes_[i], float(p[i])


if __name__ == "__main__":
    train_and_compare()
    learning_curve()
