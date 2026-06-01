import os
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from utils import (
    load_model, load_metrics, load_active_learning_log,
    load_data, evaluate_on_data, predict_single
)
from llm_fallback import classify_with_llm

# --- Configuration ---
st.set_page_config(
    page_title="Bank Transaction Categoriser", 
    page_icon="🏦", 
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --- Data Loading & Processing ---
@st.cache_resource
def load_artifacts():
    """Loads and caches ML models and evaluation metrics."""
    clf, vectorizer = load_model()
    metrics = load_metrics()
    al_log = load_active_learning_log()
    return clf, vectorizer, metrics, al_log


def get_llm_status():
    from llm_fallback import evaluate_llm_on_test_set
    return evaluate_llm_on_test_set()


# --- UI Components ---
def render_metrics_cards(baseline: float, llm_result, final_acc: float):
    """Renders top-level KPI scorecards inside a clean container."""
    with st.container(border=True):
        st.subheader("🎯 Overall Model Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Baseline Accuracy", f"{baseline:.2%}")
        with col2:
            if llm_result and llm_result.get("api_key_found"):
                llm_acc = llm_result["llm_accuracy"]
                st.metric("LLM-boosted Accuracy", f"{llm_acc:.2%}", delta=f"+{(llm_acc - baseline):.2%}")
            else:
                st.metric("LLM-boosted Accuracy", "N/A")
                st.caption("Set GEMINI_API_KEY in .env")
        with col3:
            st.metric("Final Accuracy (Active Learning)", f"{final_acc:.2%}", delta=f"+{(final_acc - baseline):.2%}")


def render_confusion_matrix(metrics: dict):
    st.markdown("### Confusion Matrix")
    st.caption("Highlights where the model is confusing specific transaction categories.")
    cm = np.array(metrics.get("confusion_matrix", []))
    classes = metrics.get("classes", [])
    
    fig = px.imshow(
        cm, x=classes, y=classes,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
        aspect="auto",
        template="plotly_white"
    )
    fig.update_layout(height=450, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width='stretch')


def render_per_category_accuracy(metrics: dict):
    st.markdown("### 📊 Per-Category Accuracy")
    st.caption("Accuracy breakdown across all identified merchant categories. *(n = sample count)*")
    per_cat = metrics.get("per_category_accuracy", {})
    
    # Count samples per category from the dataset for (n=count) badges
    df = load_data()
    counts = df["category"].value_counts()
    x_labels = [f"{cat} (n={counts.get(cat, 0)})" for cat in per_cat.keys()]
    
    fig = px.bar(
        x=x_labels, 
        y=list(per_cat.values()),
        labels={"x": "Category", "y": "Accuracy"},
        color=list(per_cat.values()),
        color_continuous_scale="Teal",
        text=[f"{a:.0%}" for a in per_cat.values()],
        template="plotly_white"
    )
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=80), showlegend=False)
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, width='stretch')


def render_latency_chart():
    st.markdown("### ⏱️ Latency Per Row")
    st.caption("Comparison of execution speed between standard ML and LLM fallback.")
    labels = ["TF-IDF + LogReg", "LLM Fallback (Gemini)"]
    values = [0.05, 1.5]  
    
    fig = px.bar(
        x=labels, y=values, 
        labels={"x": "Method", "y": "Avg Latency (seconds)"},
        color=labels, 
        text=[f"{v:.2f}s" for v in values],
        color_discrete_sequence=["#636EFA", "#EF553B"],
        template="plotly_white"
    )
    fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width='stretch')


def render_learning_curve(al_log: dict):
    st.markdown("### 📈 Active Learning Curve")
    st.caption("Tracks model improvement over sequential training rounds.")
    if not al_log or "accuracy_per_round" not in al_log:
        st.info("Run Active Learning below to generate the learning curve.")
        return

    accs = al_log["accuracy_per_round"]
    rounds = list(range(len(accs)))
    labels = ["Baseline"] + [f"Round {i}" for i in range(1, len(accs))]
    
    fig = px.line(
        x=rounds, y=accs, 
        labels={"x": "Training Round", "y": "Accuracy"}, 
        markers=True,
        template="plotly_white"
    )
    fig.add_hline(y=accs[0], line_dash="dash", line_color="#EF553B", annotation_text="Baseline")
    fig.update_xaxes(tickvals=rounds, ticktext=labels)
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    fig.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, width='stretch')


def render_comparison_table(baseline: float, llm_result, final_acc: float):
    st.markdown("### 📑 Model Comparison")

    if llm_result and llm_result.get("api_key_found"):
        llm_row = {
            "Model": "+LLM Fallback",
            "Held-out Accuracy": f"{llm_result['llm_accuracy']:.2%}",
            "LLM Calls": str(llm_result["llm_calls"]),
            "Avg Latency/Row": f"{llm_result['llm_latency_avg']:.4f}s"
        }
    else:
        llm_row = {
            "Model": "+LLM Fallback",
            "Held-out Accuracy": "Not configured",
            "LLM Calls": "N/A",
            "Avg Latency/Row": "N/A"
        }

    table_data = pd.DataFrame([
        {"Model": "Baseline (LogReg)", "Held-out Accuracy": f"{baseline:.2%}", "LLM Calls": "0", "Avg Latency/Row": "~0.05s"},
        llm_row,
        {"Model": "+Active Learning", "Held-out Accuracy": f"{final_acc:.2%}", "LLM Calls": "varies", "Avg Latency/Row": "~0.20s"},
    ])
    st.dataframe(table_data, width='stretch', hide_index=True)


def render_predict_section(clf, vectorizer):
    with st.container(border=True):
        st.markdown("### 🔮 Predict Transaction Category")
        st.caption("Test the model interactively. Low confidence predictions will trigger the LLM fallback.")
        
        # Load unique merchant names from the dataset for the dropdown
        df = load_data()
        merchants = sorted(df["merchant"].unique().tolist())
        
        # Prepend custom entry option
        options = ["✏️ Custom (type below)"] + merchants
        
        col1, col2 = st.columns(2)
        with col1:
            # Default to Starbucks if it exists, otherwise the first option
            default_idx = options.index("Starbucks") if "Starbucks" in options else 0
            selected = st.selectbox("Merchant Name", options=options, index=default_idx)
            
            # Show text input when "Custom" is selected
            if selected == "✏️ Custom (type below)":
                merchant = st.text_input("Type merchant name", placeholder="e.g., New Local Store")
            else:
                merchant = selected
        with col2:
            amount = st.number_input("Amount ($)", value=12.50, min_value=0.0, step=0.01)

        if st.button("Classify Transaction", type="primary", use_container_width=True):
            pred, conf = predict_single(clf, vectorizer, merchant, amount)
            st.success(f"**Primary Category:** {pred} &nbsp;|&nbsp; **Confidence:** {conf:.2%}")

            if conf < 0.7:
                st.warning("⚠️ Low confidence detected. Engaging LLM fallback...")
                llm_cat, latency, success = classify_with_llm(merchant, amount)
                if success:
                    st.info(f"💡 **LLM Suggestion:** {llm_cat} *(Latency: {latency:.2f}s)*")
                else:
                    st.error("❌ LLM unavailable. Retaining baseline prediction.")


def render_model_operations():
    """Handles retraining and active learning triggers."""
    with st.container(border=True):
        st.markdown("### ⚙️ Model Operations")
        st.caption("Trigger backend training pipelines directly from the dashboard.")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Run Active Learning Loop", use_container_width=True):
                with st.spinner("Executing 3 rounds of active learning..."):
                    from active_learning import run_active_learning
                    baseline_acc, accs = run_active_learning()
                st.success(f"Active learning complete! Final accuracy: {accs[-1]:.2%}")
                st.cache_resource.clear()
                st.rerun()

        with col2:
            if st.button("🔨 Retrain Baseline Model", use_container_width=True):
                with st.spinner("Retraining baseline model on core data..."):
                    from train import train_baseline
                    train_baseline()
                st.success("Model retrained successfully!")
                st.cache_resource.clear()
                st.rerun()


def render_upload_retrain_section():
    """File uploader to retrain the model on a new dataset from scratch."""
    with st.container(border=True):
        st.markdown("### 📤 Upload Dataset & Retrain")
        st.caption("Upload a new CSV to retrain the model from scratch. Must include 'merchant' and 'category' columns.")
        
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            key="dataset_upload",
            help="Required columns: merchant, category (amount is optional)"
        )
        
        if uploaded_file is not None:
            try:
                uploaded_df = pd.read_csv(uploaded_file)
                
                # Normalize column names to lowercase
                raw_cols = uploaded_df.columns.tolist()
                uploaded_df.columns = [c.lower() for c in raw_cols]
                
                # Validate required columns
                if "merchant" not in uploaded_df.columns or "category" not in uploaded_df.columns:
                    st.error(f"CSV must contain 'merchant' and 'category' columns. Found: {raw_cols}")
                    return
                
                # Show preview
                st.markdown(f"**📋 Dataset Preview** — {len(uploaded_df)} rows, {uploaded_df['category'].nunique()} categories")
                st.dataframe(uploaded_df.head(5), width='stretch', hide_index=True)
                
                # Show category distribution
                with st.expander("📊 Category Distribution"):
                    dist = uploaded_df["category"].value_counts().reset_index()
                    dist.columns = ["Category", "Count"]
                    st.dataframe(dist, width='stretch', hide_index=True)
                
                # Retrain button
                if st.button("🚀 Train Model on Uploaded Data", type="primary", use_container_width=True):
                    with st.spinner("Retraining model on uploaded dataset..."):
                        from train import train_baseline
                        train_baseline(uploaded_df)
                        # Reset active learning log since data changed
                        al_path = os.path.join(os.path.dirname(__file__), "models", "active_learning_log.json")
                        if os.path.exists(al_path):
                            os.remove(al_path)
                    st.success(f"✅ Model retrained on {len(uploaded_df)} rows with {uploaded_df['category'].nunique()} categories!")
                    st.cache_resource.clear()
                    st.rerun()
                    
            except Exception as e:
                st.error(f"Error reading file: {e}")


def render_batch_section(clf, vectorizer):
    """Template download + batch CSV upload and classification."""
    with st.container(border=True):
        st.markdown("### 📦 Batch Classification")
        st.caption("Download a template CSV, fill in merchants, upload, and get categorized results.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📄 Download Template**")
            template_df = pd.DataFrame({
                "merchant": ["Starbucks", "Uber", "Amazon"],
                "amount": [5.50, 25.00, 99.99]
            })
            csv_template = template_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Sample CSV Template",
                data=csv_template,
                file_name="transactions_template.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.caption("Contains example rows. Replace them with your own merchants.")
        
        with col2:
            st.markdown("**📤 Upload & Classify**")
            batch_file = st.file_uploader(
                "Upload CSV with merchants",
                type="csv",
                key="batch_upload",
                help="CSV must have a 'merchant' column. 'amount' is optional."
            )
        
        if batch_file is not None:
            try:
                batch_df = pd.read_csv(batch_file)
                batch_df.columns = [c.lower() for c in batch_df.columns]
                
                if "merchant" not in batch_df.columns:
                    st.error(f"CSV must contain a 'merchant' column. Found: {list(batch_df.columns)}")
                    return
                
                # Run predictions
                results = []
                progress_bar = st.progress(0)
                for i, row in batch_df.iterrows():
                    merchant_name = row["merchant"]
                    amt = row.get("amount", None)
                    pred, conf = predict_single(clf, vectorizer, merchant_name, amt)
                    results.append({
                        "merchant": merchant_name,
                        "amount": amt if pd.notna(amt) else "",
                        "predicted_category": pred,
                        "confidence": f"{conf:.2%}"
                    })
                    progress_bar.progress((i + 1) / len(batch_df))
                
                results_df = pd.DataFrame(results)
                
                st.markdown(f"**✅ Results** — {len(results_df)} transactions classified")
                st.dataframe(results_df, width='stretch', hide_index=True)
                
                # Download results
                csv_results = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Categorized CSV",
                    data=csv_results,
                    file_name="categorized_transactions.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error processing file: {e}")


# --- Main Application Loop ---
def main():
    st.title("🏦 Bank Transaction Categoriser")
    st.markdown("Monitor model performance, trigger active learning loops, and test transaction classification in real-time.")
    
    try:
        clf, vectorizer, metrics, al_log = load_artifacts()
    except FileNotFoundError:
        st.error("Model artifacts not found. Please run the training script first.")
        st.stop()

    baseline = metrics.get("baseline_accuracy", 0.0)
    final_acc = al_log["accuracy_per_round"][-1] if al_log else baseline

    from llm_fallback import evaluate_llm_on_test_set
    llm_result = evaluate_llm_on_test_set()

    render_metrics_cards(baseline, llm_result, final_acc)
    st.write("")

    # Organized Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Confusion Matrix", 
        "📈 Category Accuracies", 
        "⏱️ Latency & Learning", 
        "🔮 Comparison & Testing"
    ])

    with tab1:
        render_confusion_matrix(metrics)
    with tab2:
        render_per_category_accuracy(metrics)
    with tab3:
        render_latency_chart()
        st.divider()
        render_learning_curve(al_log)
    with tab4:
        render_comparison_table(baseline, llm_result, final_acc)
        st.write("")
        render_predict_section(clf, vectorizer)

    st.write("")
    render_model_operations()
    
    st.write("")
    render_upload_retrain_section()
    
    st.write("")
    render_batch_section(clf, vectorizer)


if __name__ == "__main__":
    main()
