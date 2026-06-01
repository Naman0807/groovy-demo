import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "synthetic_transactions.csv")


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def train_baseline(df=None):
    os.makedirs(MODELS_DIR, exist_ok=True)

    if df is None:
        df = load_data()

    X_text = df["merchant"].values
    y = df["category"].values

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), lowercase=True)
    X = vectorizer.fit_transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=1000, random_state=42, C=100)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
    report = classification_report(y_test, y_pred, output_dict=True)

    per_category = {}
    for cat in clf.classes_:
        idx = list(clf.classes_).index(cat)
        tp = cm[idx, idx]
        total = cm[idx, :].sum()
        per_category[cat] = round(tp / total, 4) if total > 0 else 0.0

    with open(os.path.join(MODELS_DIR, "model.pkl"), "wb") as f:
        pickle.dump(clf, f)
    with open(os.path.join(MODELS_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    metrics = {
        "baseline_accuracy": round(float(accuracy), 4),
        "confusion_matrix": cm.tolist(),
        "classes": clf.classes_.tolist(),
        "per_category_accuracy": per_category,
        "classification_report": report,
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Baseline accuracy: {accuracy:.4f}")
    print(f"Model saved to {MODELS_DIR}")
    return accuracy, metrics


if __name__ == "__main__":
    acc, metrics = train_baseline()
    print(f"\nPer-category accuracy:")
    for cat, acc_val in metrics["per_category_accuracy"].items():
        print(f"  {cat}: {acc_val}")
