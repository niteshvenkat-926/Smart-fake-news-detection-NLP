"""
Smart Fake News Detection Using Natural Language Processing and Machine Learning.

Streamlit Web Application providing:
- Home page (project overview, workflow, quick stats)
- News Prediction page (input validation, NLP preprocessing preview, REAL/FAKE prediction,
  model confidence score explanation, and fact-checking disclaimer)
- Model Performance page (Accuracy, Precision, Recall, F1-score, Confusion Matrix,
  Classification Report, and Model Comparison Chart)
- About Project page (architecture, methodology, dataset details, limitations)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import (
    ADVANCED_METRICS_PATH,
    ADVANCED_REPORTS_DIR,
    BEST_MODEL_PATH,
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_CHART_PATH,
    VECTORIZER_PATH,
)
from src.evaluation import plot_confusion_matrix, plot_model_comparison
from src.explainability import explain_instance_lime, plot_lime_explanation
from src.predict import (
    FACT_CHECK_WARNING,
    MODEL_SCORE_EXPLANATION,
    load_artifacts,
    predict_news,
)
from src.preprocessing import ensure_nltk_resources
from src.train import train_and_evaluate

st.set_page_config(
    page_title="Smart Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_REAL_NEWS = (
    "WASHINGTON (Reuters) - The Federal Reserve held interest rates steady on Wednesday "
    "and signaled in updated economic projections that policymakers expect inflation to "
    "cool gradually over the coming year while labor market conditions remain balanced."
)

SAMPLE_FAKE_NEWS = (
    "BREAKING SHOCKING SECRET!! Scientists confirm drinking glowing blue moon water "
    "every morning cures every disease overnight and big pharma is hiding the truth "
    "from the public! Share before they delete this!!"
)


@st.cache_resource
def init_nltk_resources() -> dict[str, bool]:
    """Ensure required NLTK corpora are available on cloud cold start."""
    return ensure_nltk_resources(download_if_missing=True)


@st.cache_resource
def get_cached_model_artifacts() -> tuple[Any, Any, dict[str, Any]] | None:
    """Load and cache trained model artifacts if available on disk."""
    if not BEST_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        return None
    return load_artifacts(BEST_MODEL_PATH, VECTORIZER_PATH, METRICS_PATH)


def load_metrics_metadata() -> dict[str, Any] | None:
    """Read evaluation metrics JSON generated during training."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_advanced_metrics() -> dict[str, Any] | None:
    """Read advanced validation JSON metrics if generated."""
    if not ADVANCED_METRICS_PATH.exists():
        return None
    try:
        return json.loads(ADVANCED_METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def inject_custom_css() -> None:
    """Apply clean, responsive styling across dashboard pages."""
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }
        .sub-header {
            font-size: 1.05rem;
            color: #475569;
            margin-bottom: 1.25rem;
        }
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_home_page(metadata: dict[str, Any] | None) -> None:
    """Render the Home overview page."""
    st.markdown(
        '<div class="main-header">📰 Smart Fake News Detection</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        "Using Natural Language Processing (NLTK & TF-IDF) and Machine Learning "
        "(Logistic Regression & Multinomial Naive Bayes)"
        "</div>",
        unsafe_allow_html=True,
    )

    st.info(
        "Welcome! Use the **Sidebar Navigation** to test news headlines or articles on "
        "the **News Prediction** page, inspect training metrics on **Model Performance**, "
        "or review methodology and limitations on **About Project**."
    )

    col1, col2, col3, col4 = st.columns(4)
    if metadata and "dataset_info" in metadata:
        ds = metadata["dataset_info"]
        best_name = metadata.get("best_model_name", "N/A")
        best_metrics = metadata.get("models", {}).get(best_name, {})
        col1.metric("Dataset Articles", f"{ds.get('total_articles', 0):,}")
        col2.metric("Best Model", best_name)
        col3.metric("Best Accuracy", f"{best_metrics.get('accuracy', 0.0) * 100:.2f}%")
        col4.metric("Best F1-Score", f"{best_metrics.get('f1_score', 0.0) * 100:.2f}%")
    else:
        col1.metric("Model Status", "Not Trained")
        col2.metric("Algorithms", "LR & NB")
        col3.metric("Vectorization", "TF-IDF")
        col4.metric("NLP Engine", "NLTK")

    st.divider()
    st.subheader("End-to-End Pipeline Overview")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 1. NLP Preprocessing")
        st.write(
            "Raw headlines and articles are normalized to lowercase, stripped of URLs, "
            "punctuation, and special characters, tokenized with NLTK, filtered for English "
            "stop words, and lemmatized."
        )
    with c2:
        st.markdown("#### 2. TF-IDF & ML Training")
        st.write(
            "Features are extracted using TF-IDF (unigrams & bigrams) fit strictly on "
            "the stratified training split to prevent data leakage. Both Logistic Regression "
            "and Multinomial Naive Bayes are evaluated."
        )
    with c3:
        st.markdown("#### 3. Prediction & Transparency")
        st.write(
            "Predictions display the cleaned text, a model confidence score with clear "
            "probabilistic caveats, and an explicit reminder that ML classification is "
            "not fact-checking verification."
        )


def render_prediction_page() -> None:
    """Render the interactive News Prediction page."""
    st.header("🔍 News Prediction")
    st.write(
        "Enter a news headline or full article below to classify its linguistic pattern "
        "as **REAL** or **FAKE**."
    )

    artifacts = get_cached_model_artifacts()
    if artifacts is None:
        st.warning(
            "No trained model artifacts found in `models/`. Click the button below "
            "or run `python -m src.train` to train the models first."
        )
        if st.button("Train Models Now"):
            with st.spinner("Downloading dataset and training models..."):
                train_and_evaluate()
                st.cache_resource.clear()
            st.success("Models trained and saved successfully! Please reload or predict.")
            st.rerun()
        return

    model, vectorizer, metadata = artifacts

    if "news_input" not in st.session_state:
        st.session_state["news_input"] = ""

    sample_col1, sample_col2, sample_col3 = st.columns([1, 1, 2])
    with sample_col1:
        if st.button("Load Sample REAL News", key="sample_real_btn"):
            st.session_state["news_input"] = SAMPLE_REAL_NEWS
    with sample_col2:
        if st.button("Load Sample FAKE News", key="sample_fake_btn"):
            st.session_state["news_input"] = SAMPLE_FAKE_NEWS
    with sample_col3:
        if st.button("Clear Input", key="clear_btn"):
            st.session_state["news_input"] = ""

    user_text = st.text_area(
        "News Headline or Article Text",
        key="news_input",
        height=200,
        placeholder="Paste a news headline or article paragraph here...",
    )

    show_lime = st.checkbox(
        "Explain prediction with LIME (token-level attribution)",
        value=False,
        key="show_lime_checkbox",
    )

    if st.button("Predict", type="primary", key="predict_btn"):
        if not user_text or not user_text.strip():
            st.error("Please enter a news headline or article before clicking Predict.")
            return

        try:
            result = predict_news(
                text=user_text,
                model=model,
                vectorizer=vectorizer,
                metadata=metadata,
            )
        except ValueError as err:
            st.error(str(err))
            return
        except FileNotFoundError as err:
            st.error(str(err))
            return

        pred = result["prediction"]
        conf_pct = result["confidence_pct"]
        probs = result["probabilities"]

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            if pred == "REAL":
                st.success(f"### Prediction: {pred}")
            else:
                st.error(f"### Prediction: {pred}")
            st.caption(f"Active Classifier: {result['model_name']}")

        with res_col2:
            st.metric("Model Confidence Score", f"{conf_pct:.2f}%")
            st.progress(min(max(result["confidence"], 0.0), 1.0))
            st.caption(
                f"Class Scores — FAKE: {probs['FAKE'] * 100:.2f}% | "
                f"REAL: {probs['REAL'] * 100:.2f}%"
            )

        st.info(f"**About this Score:** {MODEL_SCORE_EXPLANATION}")
        st.warning(FACT_CHECK_WARNING)

        st.subheader("NLP Preprocessed Text")
        st.code(result["cleaned_text"], language="text")

        with st.expander("View Step-by-Step NLP Preprocessing"):
            details = result["preprocessing_details"]
            st.markdown("**1. Lowercased:**")
            st.text(details["lowercased"][:500])
            st.markdown("**2. Punctuation & Special Characters Removed:**")
            st.text(details["no_punctuation"][:500])
            st.markdown(f"**3. Tokenized ({len(details['tokens'])} tokens):**")
            st.write(details["tokens"][:40])
            st.markdown(
                f"**4. Stop-words Removed ({len(details['filtered_tokens'])} tokens):**"
            )
            st.write(details["filtered_tokens"][:40])
            st.markdown(
                f"**5. Lemmatized Tokens ({len(details['normalized_tokens'])} tokens):**"
            )
            st.write(details["normalized_tokens"][:40])

        if show_lime:
            st.subheader("LIME Local Explainability")
            with st.spinner("Computing LIME token attributions..."):
                lime_exp = explain_instance_lime(
                    text=user_text,
                    model=model,
                    vectorizer=vectorizer,
                    num_features=10,
                    num_samples=300,
                )
            fig_lime = plot_lime_explanation(
                lime_exp,
                title=f"LIME Explanation ({result['model_name']})",
            )
            st.pyplot(fig_lime)
            plt.close(fig_lime)
            lime_df = pd.DataFrame(
                [
                    {
                        "Token": tok,
                        "LIME Weight": w,
                        "Direction": "REAL (+)" if w >= 0 else "FAKE (-)",
                    }
                    for tok, w in lime_exp["feature_weights"]
                ]
            )
            st.dataframe(lime_df, use_container_width=True, hide_index=True)


def render_performance_page(metadata: dict[str, Any] | None) -> None:
    """Render the Model Evaluation Dashboard page."""
    st.header("📊 Model Performance Dashboard")

    if not metadata or "models" not in metadata:
        st.warning(
            "Evaluation metrics are not available yet. Run `python -m src.train` "
            "to train the models and generate evaluation reports."
        )
        return

    best_model_name = metadata.get("best_model_name", "")
    models_metrics: dict[str, dict[str, Any]] = metadata["models"]
    dataset_info = metadata.get("dataset_info", {})

    st.success(f"🏆 Selected Best-Performing Model: **{best_model_name}**")

    if dataset_info:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Articles", f"{dataset_info.get('total_articles', 0):,}")
        d2.metric("Training Split (80%)", f"{dataset_info.get('train_samples', 0):,}")
        d3.metric("Test Split (20%)", f"{dataset_info.get('test_samples', 0):,}")
        d4.metric("TF-IDF Vocabulary", f"{dataset_info.get('vocabulary_size', 0):,}")

    st.subheader("Model Comparison Table")
    rows = []
    for model_name, m in models_metrics.items():
        rows.append(
            {
                "Model": model_name,
                "Selected": "Yes" if model_name == best_model_name else "No",
                "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                "Precision": f"{m['precision'] * 100:.2f}%",
                "Recall": f"{m['recall'] * 100:.2f}%",
                "F1-Score": f"{m['f1_score'] * 100:.2f}%",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Best model KPI cards
    best_m = models_metrics.get(best_model_name, next(iter(models_metrics.values())))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{best_m['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{best_m['precision'] * 100:.2f}%")
    m3.metric("Recall", f"{best_m['recall'] * 100:.2f}%")
    m4.metric("F1-Score", f"{best_m['f1_score'] * 100:.2f}%")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Model Comparison Chart")
        if MODEL_COMPARISON_CHART_PATH.exists():
            st.image(str(MODEL_COMPARISON_CHART_PATH), use_container_width=True)
        else:
            fig_cmp = plot_model_comparison(models_metrics)
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)

    with chart_col2:
        st.subheader(f"Confusion Matrix ({best_model_name})")
        if CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH), use_container_width=True)
        else:
            fig_cm = plot_confusion_matrix(
                best_m["confusion_matrix"], model_name=best_model_name
            )
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    st.subheader("Detailed Classification Reports")
    for model_name, m in models_metrics.items():
        with st.expander(
            f"{model_name} — Classification Report",
            expanded=(model_name == best_model_name),
        ):
            st.code(m["classification_report"], language="text")


def render_advanced_evaluation_page(adv: dict[str, Any] | None) -> None:
    """Render the Advanced Validation & Research Evaluation page."""
    st.header("🔬 Advanced Validation & Explainability (M.Tech Research Suite)")

    if not adv:
        st.warning(
            "Advanced evaluation outputs were not found. Run "
            "`python -m src.run_advanced_validation` to generate 5-fold CV, "
            "FP/FN error analysis, LIME explanations, and external benchmark results."
        )
        return

    cv = adv.get("cross_validation", {})
    err = adv.get("error_analysis", {})
    bias = adv.get("dataset_bias", {})
    exts = adv.get("external_evaluations", [])

    st.subheader("1. 5-Fold Stratified Cross-Validation (Zero Data Leakage)")
    cv_rows = []
    for m_name, m_data in cv.get("models", {}).items():
        s = m_data["summary"]
        cv_rows.append(
            {
                "Model": m_name,
                "Accuracy": f"{s['accuracy']['mean']:.4f} ± {s['accuracy']['std']:.4f}",
                "Precision (W)": f"{s['precision_weighted']['mean']:.4f} ± {s['precision_weighted']['std']:.4f}",
                "Recall (W)": f"{s['recall_weighted']['mean']:.4f} ± {s['recall_weighted']['std']:.4f}",
                "Weighted F1": f"{s['f1_weighted']['mean']:.4f} ± {s['f1_weighted']['std']:.4f}",
                "Macro F1": f"{s['f1_macro']['mean']:.4f} ± {s['f1_macro']['std']:.4f}",
                "ROC-AUC": f"{s['roc_auc']['mean']:.4f} ± {s['roc_auc']['std']:.4f}",
            }
        )
    if cv_rows:
        st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    cv_img = ADVANCED_REPORTS_DIR / "cv_comparison.png"
    roc_img = ADVANCED_REPORTS_DIR / "roc_pr_curves.png"
    with c1:
        if cv_img.exists():
            st.image(str(cv_img), use_container_width=True)
    with c2:
        if roc_img.exists():
            st.image(str(roc_img), use_container_width=True)

    st.subheader("2. False-Positive & False-Negative Error Analysis")
    err_rows = []
    for m_name, e_data in err.items():
        cnt = e_data["counts"]
        err_rows.append(
            {
                "Model": m_name,
                "TP": cnt["TP"],
                "TN": cnt["TN"],
                "FP (FAKE→REAL)": cnt["FP"],
                "FN (REAL→FAKE)": cnt["FN"],
                "FPR": f"{e_data['false_positive_rate']:.2%}",
                "FNR": f"{e_data['false_negative_rate']:.2%}",
                "Total Error Rate": f"{e_data['error_rate']:.2%}",
            }
        )
    if err_rows:
        st.dataframe(pd.DataFrame(err_rows), use_container_width=True, hide_index=True)

    e1, e2 = st.columns(2)
    cm_cmp_img = ADVANCED_REPORTS_DIR / "confusion_matrices_comparison.png"
    err_dist_img = ADVANCED_REPORTS_DIR / "error_analysis_distributions.png"
    with e1:
        if cm_cmp_img.exists():
            st.image(str(cm_cmp_img), use_container_width=True)
    with e2:
        if err_dist_img.exists():
            st.image(str(err_dist_img), use_container_width=True)

    st.subheader("3. Independent External Benchmark Generalization")
    if exts:
        ext_rows = []
        for ext in exts:
            for m_name, mm in ext["models"].items():
                ext_rows.append(
                    {
                        "External Dataset": ext["dataset_name"],
                        "Samples": ext["total_samples"],
                        "Avg Words": ext["avg_word_count"],
                        "OOV Rate": f"{ext['oov_stats']['oov_rate']:.2%}",
                        "Model": m_name,
                        "Accuracy": f"{mm['accuracy']:.4f}",
                        "Weighted F1": f"{mm['f1_score']:.4f}",
                        "ROC-AUC": f"{mm['roc_auc']:.4f}",
                    }
                )
        st.dataframe(pd.DataFrame(ext_rows), use_container_width=True, hide_index=True)
        ext_img = ADVANCED_REPORTS_DIR / "external_dataset_comparison.png"
        if ext_img.exists():
            st.image(str(ext_img), use_container_width=True)

    st.subheader("4. Explainability (LIME) & Dataset Bias Analysis")
    x1, x2 = st.columns(2)
    lime_img = ADVANCED_REPORTS_DIR / "lime_explanations.png"
    feat_img = ADVANCED_REPORTS_DIR / "top_features_global.png"
    with x1:
        if lime_img.exists():
            st.image(str(lime_img), use_container_width=True)
    with x2:
        if feat_img.exists():
            st.image(str(feat_img), use_container_width=True)

    if bias and "artifact_prevalence" in bias:
        st.markdown("**Observed Lexical & Publisher Bias in Internal Dataset:**")
        st.dataframe(
            pd.DataFrame(bias["artifact_prevalence"][:10]),
            use_container_width=True,
            hide_index=True,
        )


def render_about_page() -> None:
    """Render the About Project page."""
    st.header("ℹ️ About This Project")
    st.markdown(
        """
        ### Smart Fake News Detection Using NLP & Machine Learning

        #### Objective
        Build a transparent, modular NLP web application that analyzes news headlines and
        article text to classify linguistic patterns as **REAL** or **FAKE**.

        #### System Architecture
        1. **Data Loader (`src/data_loader.py`)**: Loads and normalizes the public
           `fake_or_real_news` dataset (title + body text, standardized binary labels).
        2. **NLP Preprocessor (`src/preprocessing.py`)**: Lowercasing, URL/HTML/punctuation
           removal, NLTK word tokenization, stop-word filtering, and WordNet lemmatization.
        3. **Training Pipeline (`src/train.py`)**: Uses an 80/20 stratified split with a fixed
           random seed (`42`). Fits `TfidfVectorizer` strictly on the training set to prevent
           data leakage, trains **Logistic Regression** and **Multinomial Naive Bayes**, selects
           the top F1-scoring model, and saves artifacts with `joblib`.
        4. **Prediction Engine (`src/predict.py`)**: Validates user input, runs preprocessing,
           computes class predictions and confidence scores, and surfaces clear disclaimers.
        5. **Evaluation & Visualization (`src/evaluation.py`)**: Produces Accuracy, Precision,
           Recall, F1-score, Confusion Matrix heatmaps, and Model Comparison charts.

        #### Important Limitations
        - **Not a Fact-Checker**: The classifier evaluates word distributions and stylistic
          cues learned from historical articles—it does not verify claims against external
          knowledge bases or live sources.
        - **Confidence Score Caveat**: The displayed percentage is a statistical model score
          from `predict_proba`, not a calibrated real-world probability of truth.
        - **Domain & Temporal Drift**: News topics, slang, and media outlets evolve over time;
          articles far outside the training distribution may be misclassified.
        """
    )


def main() -> None:
    """Main Streamlit application entrypoint."""
    init_nltk_resources()
    inject_custom_css()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        options=[
            "Home",
            "News Prediction",
            "Model Performance",
            "Advanced Evaluation",
            "About Project",
        ],
        index=0,
    )

    st.sidebar.divider()
    st.sidebar.caption("Smart Fake News Detection v1.1")
    st.sidebar.caption("NLP: NLTK + TF-IDF | ML: Scikit-learn + LIME")

    metadata = load_metrics_metadata()
    advanced_metrics = load_advanced_metrics()

    if page == "Home":
        render_home_page(metadata)
    elif page == "News Prediction":
        render_prediction_page()
    elif page == "Model Performance":
        render_performance_page(metadata)
    elif page == "Advanced Evaluation":
        render_advanced_evaluation_page(advanced_metrics)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()
