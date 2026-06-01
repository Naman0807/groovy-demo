import os
import json
import time
import logging
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

CATEGORIES = [
    "Food & Dining", "Transportation", "Shopping", "Entertainment", "Utilities",
    "Healthcare", "Education", "Travel", "Personal Care", "Other"
]


def get_gemini_api_key():
    load_dotenv()
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return None


def classify_with_llm(merchant, amount, categories=None, api_key=None):
    start = time.time()

    if categories is None:
        categories = CATEGORIES
    if api_key is None:
        api_key = get_gemini_api_key()

    if not api_key:
        logger.warning("No GEMINI_API_KEY found. Skipping LLM fallback.")
        return "Other", time.time() - start, False

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
        prompt = (
            f"Given merchant '{merchant}' and amount ${amount:.2f}, "
            f"categorize into one of: {', '.join(categories)}. "
            f"Return ONLY the category name."
        )

        response = model.generate_content(prompt)
        result = response.text.strip()

        for cat in categories:
            if cat.lower() == result.lower():
                elapsed = time.time() - start
                return cat, elapsed, True

        logger.warning(f"LLM returned unrecognized category: {result}")
        return "Other", time.time() - start, True

    except Exception as e:
        logger.error(f"LLM API error: {e}")
        return "Other", time.time() - start, False


def batch_classify_with_llm(transactions_df, max_calls=50):
    api_key = get_gemini_api_key()
    if not api_key:
        logger.warning("No API key available. LLM fallback disabled.")
        return transactions_df.assign(
            llm_category="Other",
            llm_latency=0.0,
            llm_called=False
        )

    results = []
    for _, row in transactions_df.iterrows():
        if len(results) >= max_calls:
            break
        cat, latency, called = classify_with_llm(row["merchant"], row["amount"], api_key=api_key)
        results.append({
            "llm_category": cat,
            "llm_latency": round(latency, 4),
            "llm_called": called,
        })

    llm_df = pd.DataFrame(results)
    padded = pd.DataFrame(
        [{"llm_category": "Other", "llm_latency": 0.0, "llm_called": False}] * (len(transactions_df) - len(results))
    )
    llm_df = pd.concat([llm_df, padded], ignore_index=True)
    return pd.concat([transactions_df.reset_index(drop=True), llm_df], axis=1)


def evaluate_llm_on_test_set(force_refresh=False):
    cache_path = os.path.join(os.path.dirname(__file__), "models", "llm_eval_cache.json")

    if not force_refresh and os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            return json.load(f)

    api_key = get_gemini_api_key()
    if not api_key:
        return None

    import pickle
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    data_dir = os.path.join(os.path.dirname(__file__), "data")

    with open(os.path.join(models_dir, "model.pkl"), "rb") as f:
        clf = pickle.load(f)
    with open(os.path.join(models_dir, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)

    df = pd.read_csv(os.path.join(data_dir, "synthetic_transactions.csv"))

    df_train, df_test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["category"]
    )

    X_test = vectorizer.transform(df_test["merchant"].values)
    y_test = df_test["category"].values

    y_pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    confidence_scores = proba.max(axis=1)

    low_conf_mask = confidence_scores < 0.7
    low_conf_indices = np.where(low_conf_mask)[0]

    llm_calls = 0
    correct = 0
    total_latency = 0.0

    for idx in low_conf_indices:
        row = df_test.iloc[idx]
        llm_cat, latency, success = classify_with_llm(row["merchant"], row["amount"], api_key=api_key)
        if success:
            if llm_cat == row["category"]:
                correct += 1
            total_latency += latency
            llm_calls += 1

    llm_accuracy = correct / llm_calls if llm_calls > 0 else 0.0
    avg_latency = total_latency / llm_calls if llm_calls > 0 else 0.0
    estimated_cost = llm_calls * 0.0001

    from datetime import datetime
    result = {
        "llm_accuracy": round(llm_accuracy, 4),
        "llm_latency_avg": round(avg_latency, 4),
        "llm_calls": llm_calls,
        "total_low_conf": int(len(low_conf_indices)),
        "estimated_cost": round(estimated_cost, 6),
        "timestamp": datetime.now().isoformat(),
        "api_key_found": True,
    }

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


if __name__ == "__main__":
    cat, latency, success = classify_with_llm("Starbucks", 5.75)
    print(f"Category: {cat}, Latency: {latency:.4f}s, Success: {success}")
