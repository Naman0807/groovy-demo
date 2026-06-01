import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "synthetic_transactions.csv")


def load_model():
    with open(os.path.join(MODELS_DIR, "model.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    return clf, vectorizer


def load_metrics():
    with open(os.path.join(MODELS_DIR, "metrics.json"), "r") as f:
        return json.load(f)


def load_active_learning_log():
    path = os.path.join(MODELS_DIR, "active_learning_log.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def load_data():
    return pd.read_csv(DATA_PATH)


def evaluate_on_data(clf, vectorizer, df=None):
    if df is None:
        df = load_data()
    X = vectorizer.transform(df["merchant"].values)
    y = df["category"].values
    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred, labels=clf.classes_)
    report = classification_report(y, y_pred, output_dict=True)
    per_cat = {}
    for cat in clf.classes_:
        idx = list(clf.classes_).index(cat)
        tp = cm[idx, idx]
        total = cm[idx, :].sum()
        per_cat[cat] = round(tp / total, 4) if total > 0 else 0.0
    return {
        "accuracy": round(float(acc), 4),
        "confusion_matrix": cm.tolist(),
        "classes": clf.classes_.tolist(),
        "per_category_accuracy": per_cat,
        "classification_report": report,
    }


def predict_single(clf, vectorizer, merchant, amount=None):
    X = vectorizer.transform([merchant])
    pred = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    confidence = float(proba.max())
    return pred, confidence
