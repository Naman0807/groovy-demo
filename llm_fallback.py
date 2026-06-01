import os
import time
import logging
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

CATEGORIES = [
    "Food & Dining", "Transportation", "Shopping", "Entertainment", "Utilities",
    "Healthcare", "Education", "Travel", "Personal Care", "Other"
]


def get_gemini_api_key():
    load_dotenv()  # Load .env file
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
        model = genai.GenerativeModel("gemini-2.5-flashs")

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
    import pandas as pd
    padded = pd.DataFrame(
        [{"llm_category": "Other", "llm_latency": 0.0, "llm_called": False}] * (len(transactions_df) - len(results))
    )
    llm_df = pd.concat([llm_df, padded], ignore_index=True)
    return pd.concat([transactions_df.reset_index(drop=True), llm_df], axis=1)


if __name__ == "__main__":
    cat, latency, success = classify_with_llm("Starbucks", 5.75)
    print(f"Category: {cat}, Latency: {latency:.4f}s, Success: {success}")
