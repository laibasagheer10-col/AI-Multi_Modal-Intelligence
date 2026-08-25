import os
import re
import sys
import logging
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt
import cv2

# Prevent closed file errors in Streamlit multi-threading / re-runs
class SafeStream:
    def __init__(self, target):
        self._target = target

    def write(self, s):
        try:
            if self._target and not getattr(self._target, "closed", False):
                return self._target.write(s)
        except Exception:
            pass

    def flush(self):
        try:
            if self._target and not getattr(self._target, "closed", False):
                return self._target.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._target, name)

if not isinstance(sys.stdout, SafeStream):
    sys.stdout = SafeStream(sys.stdout)
if not isinstance(sys.stderr, SafeStream):
    sys.stderr = SafeStream(sys.stderr)

logging.raiseExceptions = False

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

# Page setup - MUST be the first Streamlit command called
st.set_page_config(page_title="AI Multi-Modal Intelligence Platform", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Imports from original src modules
# ---------------------------------------------------------------------------
# Reddit Scraping & Cleaning
from src.data_collection.reddit_scraper import RedditScraper
from src.preprocessing.cleaner import DataCleaner
from src.data_loader.loader import load_reddit_data

# EDA
from src.eda.overview import get_dataset_overview, analyze_missing_values, analyze_duplicates
from src.eda.statistics import get_numerical_statistics, get_categorical_analysis, get_text_analysis
from src.eda.outliers import analyze_outliers
from src.eda.correlation import get_correlation_matrix
from src.eda.visualizations import generate_all_visualizations

# Classical Machine Learning
from sklearn.datasets import load_breast_cancer, load_diabetes
from src.ml.trainer import UniversalTrainer
from src.ml.model_registry import get_classification_models, get_regression_models

# Deep Learning (ANN & CNN)
import tensorflow as tf
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.ml.preprocessing import build_preprocessor, prepare_data
from src.deep_learning.ann.model import (
    build_custom_ann_model,
    calculate_architecture_table,
    generate_layer_explanations,
    get_keras_model_summary_text,
    SUPPORTED_ACTIVATIONS,
    SUPPORTED_OPTIMIZERS,
)
from src.deep_learning.ann.trainer import (
    train_ann,
    train_custom_ann,
    compare_ann_optimizers,
    evaluate_custom_ann,
)
from src.deep_learning.ann.predictor import predict_tabular, predict_custom_ann_single
from src.deep_learning.cnn.predictor import predict_image

# Vehicle Detection
from src.computer_vision.vehicle_monitoring import VehicleProcessor, VehicleDetector
from src.computer_vision.vehicle_monitoring.config import SUPPORTED_VEHICLE_CLASSES

# Chart Analysis
from src.computer_vision.chart_analysis.service import ChartAnalysisService, DISPLAY_NAMES
from src.computer_vision.chart_analysis.predictor import SELECTED_CLASSES

# AI Chatbot (standalone module — no RAG, no other module dependencies)
from src.chatbot.chatbot import (
    chat as chatbot_chat,
    test_ollama_connection,
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaModelError,
    EmptyMessageError,
    ChatbotError,
)
from src.chatbot.config import MODEL_NAME as CHATBOT_MODEL_NAME

# RAG Project Knowledge Chatbot (grounded in repository documentation via FAISS)
from rag.rag_pipeline import (
    query_rag,
    test_ollama_status as test_rag_ollama_status,
    NOT_FOUND_MESSAGE,
)
from rag.ingestion import build_knowledge_base
from rag.config import DOCUMENTS_DIR as RAG_DOCUMENTS_DIR

# Google Lens / Reverse Search
from src.google_lens import GoogleLensService, GoogleLensPipelineResult

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "reddit_keyword" not in st.session_state:
    st.session_state.reddit_keyword = "need flutter developer"
if "reddit_results" not in st.session_state:
    st.session_state.reddit_results = None
if "reddit_report" not in st.session_state:
    st.session_state.reddit_report = None
if "active_chart_name" not in st.session_state:
    st.session_state.active_chart_name = None
if "active_chart_image" not in st.session_state:
    st.session_state.active_chart_image = None
if "active_chart_prediction" not in st.session_state:
    st.session_state.active_chart_prediction = None
if "active_chart_extraction" not in st.session_state:
    st.session_state.active_chart_extraction = None
if "ann_training_in_progress" not in st.session_state:
    st.session_state.ann_training_in_progress = False

# Standalone Chatbot session state
if "chatbot_history" not in st.session_state:
    st.session_state.chatbot_history = []  # list of {"role": "user"|"assistant", "content": str}
if "chatbot_ollama_status" not in st.session_state:
    st.session_state.chatbot_ollama_status = None  # cached health check result

# RAG Chatbot session state
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []  # list of {"question": str, "answer": str, "sources": list, "context_found": bool}
if "rag_ollama_status" not in st.session_state:
    st.session_state.rag_ollama_status = None
if "rag_query_input" not in st.session_state:
    st.session_state.rag_query_input = ""

# Google Lens session state
if "google_lens_result" not in st.session_state:
    st.session_state.google_lens_result = None
if "google_lens_service" not in st.session_state:
    st.session_state.google_lens_service = GoogleLensService()
if "google_lens_in_progress" not in st.session_state:
    st.session_state.google_lens_in_progress = False

# ---------------------------------------------------------------------------
# Navigation Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("✦ AI Multi-Modal Platform")
st.sidebar.write("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "📥 Reddit & EDA",
        "🤖 Machine Learning",
        "🧠 ANN",
        "🔢 CNN",
        "🚗 Vehicle Detection",
        "📊 Chart Analysis",
        "💬 AI Chatbot",
        "🧠 RAG Chatbot",
        "🔎 Google Lens / Reverse Image Search",
    ]
)

st.sidebar.write("---")
st.sidebar.caption("Antigravity AI Platform v2.0")

# ---------------------------------------------------------------------------
# Cached Resources
# ---------------------------------------------------------------------------
@st.cache_resource
def get_chart_service():
    return ChartAnalysisService()

@st.cache_data
def get_mnist_data():
    (_, _), (X_test_img, y_test_img) = tf.keras.datasets.mnist.load_data()
    X_test_img = X_test_img.astype(np.float32) / 255.0
    X_test_img = np.expand_dims(X_test_img, axis=-1)
    return X_test_img, y_test_img

@st.cache_resource
def load_cnn_model():
    model_path = Path("models/deep_learning/cnn_model.keras")
    if model_path.exists():
        return tf.keras.models.load_model(str(model_path))
    return None

@st.cache_resource
def load_ann_model():
    model_path = Path("models/deep_learning/ann_model.keras")
    if model_path.exists():
        return tf.keras.models.load_model(str(model_path))
    return None


# ---------------------------------------------------------------------------
# 📥 REDDIT & EDA PAGE
# ---------------------------------------------------------------------------
def show_reddit_eda():
    st.title("📥 Reddit & EDA")
    st.write("---")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Data Collection Control")
        keyword = st.text_input("Search Keyword", value=st.session_state.reddit_keyword)
        st.session_state.reddit_keyword = keyword
        
        max_res = st.slider("Max Posts to Scrape", min_value=1, max_value=25, value=5)
        scroll_pgs = st.slider("Browser scroll rounds", min_value=1, max_value=5, value=2)
        
        start_scrape = st.button("Start Scraping", type="primary")

    with col2:
        st.subheader("Scraping & Cleaning Status")
        if start_scrape:
            if not keyword or not keyword.strip():
                st.warning("Please enter a keyword.")
            else:
                status_box = st.empty()
                try:
                    # Step 1: Searching Reddit
                    status_box.info("🔍 [1] Reddit scraping started — Searching Reddit...")
                    scraper = RedditScraper(headless=False)
                    
                    with scraper:
                        status_box.info("🚀 [2-4] Playwright started, Chromium launched visibly.")
                        discovered_urls = scraper.discover_post_links(search_query=keyword, pages=scroll_pgs, max_links=max_res)
                        
                        if not discovered_urls:
                            status_box.warning("No Reddit posts were found for this keyword.")
                            st.session_state.reddit_results = None
                            st.session_state.reddit_report = None
                        else:
                            # Step 2: Scraping Reddit posts
                            status_box.info(f"📥 [5-8] Scraping {len(discovered_urls)} Reddit posts...")
                            posts = scraper.scrape_urls(discovered_urls, max_results=max_res, keyword=keyword)
                            
                            if not posts:
                                status_box.warning("No Reddit posts were found for this keyword.")
                                st.session_state.reddit_results = None
                                st.session_state.reddit_report = None
                            else:
                                # Step 3: Preparing dataset
                                status_box.info(f"📦 [9] Saving CSV — Posts collected: {len(posts)}")
                                raw_csv, raw_json = scraper.save_raw_data(posts, filename_prefix="reddit_posts")
                                
                                raw_df = pd.read_csv(raw_csv)
                                cleaner = DataCleaner(raw_df)
                                clean_df, report = cleaner.clean()
                                cleaner.save_processed_data("reddit_clean.csv")
                                
                                # Step 4: Running EDA
                                status_box.info("📊 [10] Running EDA...")
                                safe_keyword = re.sub(r'[^a-zA-Z0-9]', '_', keyword.strip().lower())
                                eda_fig_dir = Path("reports/eda/figures") / safe_keyword
                                eda_fig_dir.mkdir(parents=True, exist_ok=True)
                                generate_all_visualizations(clean_df, eda_fig_dir)
                                
                                st.session_state.reddit_results = clean_df
                                st.session_state.reddit_report = report
                                status_box.success("✅ Scraping completed successfully.")
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc()
                    logging.error("Error during scraping/cleaning:\n%s", tb)
                    
                    # Display full traceback in Streamlit so it's always visible
                    st.error(f"Full traceback:\n```\n{tb}\n```")
                    
                    if "chromium" in str(e).lower() or "browser" in str(e).lower() or "playwright" in str(e).lower():
                        status_box.error(f"Unable to start Chromium browser. Error: {e}")
                    elif "reddit" in str(e).lower():
                        status_box.error(f"Unable to access Reddit right now. Error: {e}")
                    else:
                        status_box.error(f"Pipeline error. Error details: {e}")
        
        # Display existing report
        report = st.session_state.reddit_report
        if report:
            st.json(report)
        else:
            st.info("No scraping run has been performed in this session yet.")
            
    st.write("---")
    st.subheader("Processed Lead Data Preview")
    
    # Load dataset if it exists on disk or state
    df = st.session_state.reddit_results
    if df is None:
        try:
            df = load_reddit_data()
            st.session_state.reddit_results = df
        except Exception:
            pass
            
    if df is not None and len(df) > 0:
        # Display Scraping Status Metrics
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Keyword Searched", st.session_state.reddit_keyword or "None")
        with col_m2:
            st.metric("Clean Records Scraped", len(df))
        with col_m3:
            dup_removed = st.session_state.reddit_report.get("duplicates_removed", 0) if st.session_state.reddit_report else 0
            st.metric("Duplicates Removed", dup_removed)
            
        st.markdown("### 🗃️ Scraped Reddit Data Table")
        st.dataframe(df, use_container_width=True)
        
        st.write("---")
        st.subheader("Exploratory Data Analysis (EDA) Insights")
        
        try:
            overview = get_dataset_overview(df)
            missing_df = analyze_missing_values(df)
            dup_res = analyze_duplicates(df)
            num_stats = get_numerical_statistics(df)
            cat_analysis = get_categorical_analysis(df)
            text_df, text_summary = get_text_analysis(df)
            outlier_df, outlier_summary = analyze_outliers(df)
            corr_matrix = get_correlation_matrix(df)
            
            # EDA report sections
            tab_overview, tab_quality, tab_stats, tab_corr, tab_outlier, tab_visualizations = st.tabs([
                "📋 1. Dataset Overview",
                "🔍 2. Data Quality",
                "📊 3. Statistical Analysis",
                "📈 4. Correlation Analysis",
                "🎯 5. Outlier Analysis",
                "🖼️ 6. Visualizations"
            ])
            
            with tab_overview:
                st.markdown("#### Shape of Dataset")
                st.write(f"Total Rows: **{overview['rows']}**")
                st.write(f"Total Columns: **{overview['columns_count']}**")
                st.write(f"Memory Usage: **{overview['memory_usage']}** bytes")
                
                st.markdown("#### Columns and Data Types")
                dtypes_df = pd.DataFrame({
                    "Column Name": list(overview["dtypes"].keys()),
                    "Data Type": [str(v) for v in overview["dtypes"].values()]
                })
                st.dataframe(dtypes_df, use_container_width=True)
                
                st.markdown("#### First 5 Rows Preview")
                st.dataframe(overview["head"], use_container_width=True)
                
            with tab_quality:
                st.markdown("#### Missing Values per Column")
                st.dataframe(missing_df, use_container_width=True)
                
                st.markdown("#### Duplicate Count")
                st.write(f"Total Duplicate Rows: **{dup_res['total_duplicates']}**")
                st.write(f"Duplicate Percentage: **{dup_res['duplicate_percentage']}%**")
                
            with tab_stats:
                st.markdown("#### Numerical Statistics")
                if not num_stats.empty:
                    st.dataframe(num_stats, use_container_width=True)
                else:
                    st.info("No numerical columns found in the dataset.")
                    
                st.markdown("#### Categorical Analysis")
                if cat_analysis:
                    for col, details in cat_analysis.items():
                        st.markdown(f"**Column: `{col}`**")
                        st.write(f"Unique Value Count: **{details['unique_count']}**")
                        top_df = pd.DataFrame(details["top_categories"].items(), columns=["Category", "Count"])
                        st.dataframe(top_df, use_container_width=True)
                else:
                    st.info("No categorical columns found.")
                    
                st.markdown("#### Text Columns Length Statistics")
                st.write(f"Average Title Length (characters): **{text_summary['avg_title_length']}**")
                st.write(f"Average Post Text Length (characters): **{text_summary['avg_post_text_length']}**")
                st.write(f"Average Words in Title: **{text_summary['avg_title_words']}**")
                st.write(f"Average Words in Post Text: **{text_summary['avg_post_words']}**")
                
                st.markdown("#### Top Frequent Words in Post Text")
                words_df = pd.DataFrame(text_summary["top_frequent_words"].items(), columns=["Word", "Frequency"])
                st.dataframe(words_df, use_container_width=True)
                
            with tab_corr:
                st.markdown("#### Pearson Correlation Matrix")
                if not corr_matrix.empty and len(corr_matrix.columns) > 1:
                    st.dataframe(corr_matrix, use_container_width=True)
                else:
                    st.info("Not enough numerical columns to display correlation matrix.")
                    
            with tab_outlier:
                st.markdown("#### Outliers Summary (Interquartile Range Method)")
                if not outlier_df.empty:
                    st.dataframe(outlier_df, use_container_width=True)
                else:
                    st.info("No suitable numerical columns available for outlier analysis.")
                    
            with tab_visualizations:
                safe_keyword = re.sub(r'[^a-zA-Z0-9]', '_', (st.session_state.reddit_keyword or "default").strip().lower())
                eda_fig_dir = Path("reports/eda/figures") / safe_keyword
                
                if eda_fig_dir.exists():
                    st.markdown("### Generated Distribution Plots")
                    plot_cols = st.columns(2)
                    
                    plots = [
                        ("Line Chart: Post Scores Sequence", "line_chart.png"),
                        ("Bar Chart: Subreddit Distribution", "bar_chart.png"),
                        ("Histogram: Post Text Length Distribution", "histogram.png"),
                        ("Scatter Plot: Title vs Post Length", "scatter_plot.png"),
                        ("Box Plot: Post Text Outliers", "box_plot.png"),
                        ("Correlation Heatmap", "correlation_heatmap.png"),
                    ]
                    
                    for idx, (plot_title, filename) in enumerate(plots):
                        plot_path = eda_fig_dir / filename
                        if plot_path.exists():
                            with plot_cols[idx % 2]:
                                st.markdown(f"**{plot_title}**")
                                st.image(str(plot_path), use_container_width=True)
                else:
                    st.warning("Visualizations have not been generated for this run yet.")
        except Exception as eda_err:
            import traceback
            tb = traceback.format_exc()
            logging.error("EDA Generation Error:\n%s", tb)
            st.error(f"EDA could not be completed. Error details: {eda_err}\n\nFull traceback:\n```\n{tb}\n```")
    else:
        st.warning("No clean Reddit records are available to preview. Run the scraper or load raw data to begin.")

# ---------------------------------------------------------------------------
# 🤖 MACHINE LEARNING PAGE
# ---------------------------------------------------------------------------
def show_machine_learning():
    st.title("🤖 Machine Learning")
    st.write("---")

    # Session State Initialization for ML
    if "ml_dataset" not in st.session_state:
        st.session_state.ml_dataset = None
    if "ml_dataset_name" not in st.session_state:
        st.session_state.ml_dataset_name = ""
    if "ml_trainer" not in st.session_state:
        st.session_state.ml_trainer = None
    if "ml_results_df" not in st.session_state:
        st.session_state.ml_results_df = None
    if "ml_charts" not in st.session_state:
        st.session_state.ml_charts = {}
    if "ml_pred_result" not in st.session_state:
        st.session_state.ml_pred_result = None

    # Step 1: Upload Dataset / Load Demo
    st.subheader("📂 1. Dataset Upload & Exploration")
    col_up, col_demo = st.columns([2, 1])

    with col_up:
        uploaded_file = st.file_uploader(
            "Upload your dataset (.csv)",
            type=["csv"],
            help="Select any tabular CSV file containing numeric or categorical columns.",
            key="ml_csv_uploader"
        )
        if uploaded_file is not None:
            if st.session_state.ml_dataset_name != uploaded_file.name:
                try:
                    df_uploaded = pd.read_csv(uploaded_file)
                    st.session_state.ml_dataset = df_uploaded
                    st.session_state.ml_dataset_name = uploaded_file.name
                    # Reset trained model state on new dataset
                    st.session_state.ml_trainer = None
                    st.session_state.ml_results_df = None
                    st.session_state.ml_charts = {}
                    st.session_state.ml_pred_result = None
                    st.success(f"✅ Successfully loaded `{uploaded_file.name}`")
                except Exception as upload_err:
                    st.error(f"Error reading CSV file: {upload_err}")

    with col_demo:
        st.write("Or explore with a sample dataset:")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if st.button("Load Breast Cancer (Clf)", use_container_width=True):
                cancer = load_breast_cancer(as_frame=True)
                df_demo = cancer.frame.copy()
                st.session_state.ml_dataset = df_demo
                st.session_state.ml_dataset_name = "breast_cancer_sample.csv"
                st.session_state.ml_trainer = None
                st.session_state.ml_results_df = None
                st.session_state.ml_charts = {}
                st.session_state.ml_pred_result = None
                st.rerun()
        with col_d2:
            if st.button("Load Diabetes (Reg)", use_container_width=True):
                diab = load_diabetes(as_frame=True)
                df_demo = diab.frame.copy()
                st.session_state.ml_dataset = df_demo
                st.session_state.ml_dataset_name = "diabetes_sample.csv"
                st.session_state.ml_trainer = None
                st.session_state.ml_results_df = None
                st.session_state.ml_charts = {}
                st.session_state.ml_pred_result = None
                st.rerun()

    df = st.session_state.ml_dataset

    if df is None or df.empty:
        st.info("👆 Please upload a CSV file or click one of the sample dataset buttons above to get started.")
        return

    # Dataset Summary Metrics
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    missing_count = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())

    st.markdown(f"#### 📊 Dataset: `{st.session_state.ml_dataset_name}`")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Columns", f"{len(df.columns)}")
    m3.metric("Numerical", f"{len(num_cols)}")
    m4.metric("Categorical", f"{len(cat_cols)}")
    m5.metric("Missing Values", f"{missing_count:,}")
    m6.metric("Duplicate Rows", f"{dup_count:,}")

    with st.expander("🔍 View Raw Dataset Preview & Column Types", expanded=False):
        st.dataframe(df.head(15), use_container_width=True)
        type_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Non-Null Count": [int(df[c].count()) for c in df.columns],
            "Unique Values": [int(df[c].nunique()) for c in df.columns],
        })
        st.dataframe(type_df, use_container_width=True)

    st.write("---")

    # Step 2: Problem Configuration
    st.subheader("⚙️ 2. Problem Setup & Feature Selection")
    c_prob, c_target = st.columns(2)

    with c_prob:
        problem_type = st.radio(
            "What type of Machine Learning problem do you want to solve?",
            options=["Classification", "Regression"],
            horizontal=True,
            help="Choose Classification for categorical/discrete targets, or Regression for continuous numeric targets."
        )

    with c_target:
        # Default target suggestion
        candidate_target = df.columns[-1]
        target_col = st.selectbox(
            "Select the target column",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,
            help="The target column will be predicted and excluded from input features."
        )

    # Feature Selection (Exclude Target)
    available_features = [c for c in df.columns if c != target_col]
    if not available_features:
        st.error("No input features remaining after selecting target column.")
        return

    st.markdown("#### Select Input Features")
    col_sel1, col_sel2 = st.columns([3, 1])
    with col_sel1:
        selected_features = st.multiselect(
            "Which columns do you want to use as input features?",
            options=available_features,
            default=available_features,
            help="Select the subset of features to train on."
        )
    with col_sel2:
        st.write("")
        st.write("")
        if st.button("Select All Features", use_container_width=True):
            selected_features = available_features

    if not selected_features:
        st.warning("Please select at least one input feature to train.")
        return

    # Model Selection
    st.write("---")
    st.subheader("🤖 3. Model Selection & Training")

    if problem_type == "Classification":
        available_models = list(get_classification_models().keys())
    else:
        available_models = list(get_regression_models().keys())

    col_m1, col_m2 = st.columns([2.5, 1])
    with col_m1:
        model_choice_mode = st.radio(
            "Model Selection Mode",
            options=["Train All Models (Comparison)", "Select Specific Models"],
            horizontal=True
        )

    if model_choice_mode == "Select Specific Models":
        models_to_train = st.multiselect(
            "Choose model(s) to train",
            options=available_models,
            default=[available_models[0]],
        )
    else:
        models_to_train = available_models

    with col_m2:
        test_split = st.slider("Test Set Split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

    if st.button("🚀 Train Model(s)", type="primary", use_container_width=True):
        if not models_to_train:
            st.error("Please select at least one model to train.")
        else:
            with st.spinner(f"Training {len(models_to_train)} model(s) with cross-validation..."):
                try:
                    trainer = UniversalTrainer(
                        df=df,
                        target_column=target_col,
                        problem_type=problem_type.lower(),
                        feature_columns=selected_features,
                        selected_models=models_to_train,
                        test_size=test_split,
                        random_state=42,
                    )
                    results_df = trainer.train_and_evaluate()
                    reports_dict = trainer.save_reports_and_visualizations()

                    st.session_state.ml_trainer = trainer
                    st.session_state.ml_results_df = results_df
                    st.session_state.ml_charts = reports_dict.get("charts", {})
                    st.session_state.ml_pred_result = None
                    st.success(f"✅ Successfully trained {len(models_to_train)} model(s)!")
                except Exception as train_err:
                    import traceback
                    tb = traceback.format_exc()
                    st.error(f"Model training failed: {train_err}\n\n```\n{tb}\n```")

    # Step 4: Display Results & Evaluation
    if st.session_state.ml_results_df is not None and not st.session_state.ml_results_df.empty:
        trainer = st.session_state.ml_trainer
        results_df = st.session_state.ml_results_df
        best_model_info = trainer.select_best_model() if trainer else {}

        st.write("---")
        st.subheader("📈 4. Model Evaluation & Comparison Results")

        if best_model_info:
            best_name = best_model_info.get("model_name", "N/A")
            if problem_type == "Classification":
                best_metric_val = best_model_info.get("test_metrics", {}).get("f1_score", "N/A")
                st.info(f"🏆 **Best Performing Model**: `{best_name}` — **F1-Score**: `{best_metric_val}` | **CV Score**: `{best_model_info.get('best_cv_score', 'N/A')}`")
            else:
                best_metric_val = best_model_info.get("test_metrics", {}).get("r2_score", "N/A")
                st.info(f"🏆 **Best Performing Model**: `{best_name}` — **R² Score**: `{best_metric_val}` | **CV Score**: `{best_model_info.get('best_cv_score', 'N/A')}`")

        # Display Metrics Table
        if problem_type == "Classification":
            metric_cols_to_show = [c for c in ["model_name", "cv_score", "accuracy", "precision", "recall", "f1_score"] if c in results_df.columns]
            st.dataframe(results_df[metric_cols_to_show], use_container_width=True)
        else:
            metric_cols_to_show = [c for c in ["model_name", "cv_score", "r2_score", "mae", "mse", "rmse"] if c in results_df.columns]
            st.dataframe(results_df[metric_cols_to_show], use_container_width=True)

        # Visualizations
        st.markdown("#### 📊 Evaluation Visualizations")
        charts = st.session_state.ml_charts
        comp_bar_path = charts.get("model_comparison_bar")
        cm_path = charts.get("confusion_matrix")
        act_path = charts.get("actual_vs_predicted")
        res_path = charts.get("residuals_plot")

        vis_cols = st.columns(2)
        with vis_cols[0]:
            if comp_bar_path and Path(comp_bar_path).exists():
                st.markdown("**Model Performance Comparison**")
                st.image(str(comp_bar_path), use_container_width=True)
            elif problem_type == "Regression" and act_path and Path(act_path).exists():
                st.markdown("**Actual vs Predicted Values**")
                st.image(str(act_path), use_container_width=True)

        with vis_cols[1]:
            if problem_type == "Classification" and cm_path and Path(cm_path).exists():
                st.markdown(f"**Confusion Matrix ({best_model_info.get('model_name', 'Best Model')})**")
                st.image(str(cm_path), use_container_width=True)
            elif problem_type == "Regression" and res_path and Path(res_path).exists():
                st.markdown(f"**Residuals Distribution ({best_model_info.get('model_name', 'Best Model')})**")
                st.image(str(res_path), use_container_width=True)

        # Step 5: Live Inference Section
        st.write("---")
        st.subheader("🔮 5. Live Prediction on New Inputs")
        st.write(
            f"Enter values for the **{len(trainer.feature_names)} input features** below to predict **`{target_col}`** "
            "using the trained pipeline."
        )

        trained_model_names = [r["model_name"] for r in trainer.results]
        selected_pred_model = st.selectbox(
            "Select model to use for prediction",
            options=trained_model_names,
            index=0
        )

        st.markdown("##### 📝 Feature Input Values")
        pred_inputs = {}
        input_cols = st.columns(min(3, max(1, len(trainer.feature_names))))

        for idx, feat in enumerate(trainer.feature_names):
            with input_cols[idx % len(input_cols)]:
                series = df[feat].dropna()
                if pd.api.types.is_numeric_dtype(series):
                    min_v = float(series.min()) if not series.empty else 0.0
                    max_v = float(series.max()) if not series.empty else 100.0
                    default_v = float(series.median()) if not series.empty else 0.0
                    # Check if integer
                    if pd.api.types.is_integer_dtype(series):
                        pred_inputs[feat] = st.number_input(
                            f"What is the {feat}?",
                            value=int(default_v),
                            step=1,
                            key=f"pred_in_{feat}"
                        )
                    else:
                        step_val = max(0.01, round((max_v - min_v) / 100, 2)) if max_v > min_v else 0.1
                        pred_inputs[feat] = st.number_input(
                            f"What is the {feat}?",
                            value=float(default_v),
                            step=step_val,
                            format="%.4f" if step_val < 0.1 else "%.2f",
                            key=f"pred_in_{feat}"
                        )
                elif pd.api.types.is_bool_dtype(series):
                    pred_inputs[feat] = st.selectbox(
                        f"What is the {feat}?",
                        options=[True, False],
                        key=f"pred_in_{feat}"
                    )
                else:
                    unique_vals = series.unique().tolist()
                    if not unique_vals:
                        unique_vals = ["Default"]
                    pred_inputs[feat] = st.selectbox(
                        f"What is the {feat}?",
                        options=unique_vals,
                        key=f"pred_in_{feat}"
                    )

        st.write("")
        if st.button(f"🔮 Predict {target_col}", type="primary", use_container_width=True):
            try:
                prediction_res = trainer.predict_single(pred_inputs, model_name=selected_pred_model)
                st.session_state.ml_pred_result = prediction_res
            except Exception as pred_err:
                st.error(f"Prediction failed: {pred_err}")

        # Display Prediction Result
        if st.session_state.ml_pred_result is not None:
            p_res = st.session_state.ml_pred_result
            st.markdown("### 🎯 Prediction Output")
            
            if problem_type == "Classification":
                st.success(f"### Predicted `{target_col}`: **{p_res['prediction']}**")
                
                probs = p_res.get("probabilities", {})
                if probs:
                    st.markdown("#### Class Confidence Probabilities:")
                    prob_cols = st.columns(min(4, len(probs)))
                    for p_idx, (cls_name, prob_val) in enumerate(probs.items()):
                        with prob_cols[p_idx % len(prob_cols)]:
                            st.metric(label=f"Class: {cls_name}", value=f"{prob_val}%")
                            st.progress(min(1.0, prob_val / 100.0))
            else:
                st.success(f"### Predicted `{target_col}`: **{p_res['prediction']:,.4f}**")

# ---------------------------------------------------------------------------
# 🧠 ANN PAGE (ARTIFICIAL NEURAL NETWORK MODULE)
# ---------------------------------------------------------------------------
def show_ann():
    st.title("🧠 Artificial Neural Network (ANN)")
    st.write("---")

    # Session State Initialization for ANN
    if "ann_dataset" not in st.session_state:
        st.session_state.ann_dataset = None
    if "ann_dataset_name" not in st.session_state:
        st.session_state.ann_dataset_name = ""
    if "ann_layers" not in st.session_state:
        st.session_state.ann_layers = [
            {"neurons": 128, "activation": "relu", "dropout": 0.0},
            {"neurons": 64, "activation": "relu", "dropout": 0.0},
        ]
    if "ann_selected_features" not in st.session_state:
        st.session_state.ann_selected_features = []
    if "ann_model" not in st.session_state:
        st.session_state.ann_model = None
    if "ann_history" not in st.session_state:
        st.session_state.ann_history = None
    if "ann_preprocessor" not in st.session_state:
        st.session_state.ann_preprocessor = None
    if "ann_label_encoder" not in st.session_state:
        st.session_state.ann_label_encoder = None
    if "ann_feature_names" not in st.session_state:
        st.session_state.ann_feature_names = []
    if "ann_eval_results" not in st.session_state:
        st.session_state.ann_eval_results = None
    if "ann_pred_result" not in st.session_state:
        st.session_state.ann_pred_result = None
    if "ann_problem_type" not in st.session_state:
        st.session_state.ann_problem_type = "Classification"
    if "ann_target_col" not in st.session_state:
        st.session_state.ann_target_col = ""

    # -----------------------------------------------------------------------
    # Step 1: Dataset Upload & Information
    # -----------------------------------------------------------------------
    st.subheader("📁 1. ANN Dataset Upload")
    col_up, col_demo = st.columns([2, 1])

    with col_up:
        uploaded_ann_file = st.file_uploader(
            "Upload CSV Dataset",
            type=["csv"],
            help="Select any tabular CSV dataset with numerical or categorical features.",
            key="ann_csv_uploader"
        )
        if uploaded_ann_file is not None:
            if st.session_state.ann_dataset_name != uploaded_ann_file.name:
                try:
                    df_ann = pd.read_csv(uploaded_ann_file)
                    # Reset old model and state on dataset change
                    st.session_state.ann_dataset = df_ann
                    st.session_state.ann_dataset_name = uploaded_ann_file.name
                    st.session_state.ann_model = None
                    st.session_state.ann_history = None
                    st.session_state.ann_eval_results = None
                    st.session_state.ann_pred_result = None
                    st.session_state.ann_selected_features = []
                    st.success(f"✅ Loaded `{uploaded_ann_file.name}` ({len(df_ann):,} rows, {len(df_ann.columns)} columns)")
                except Exception as e:
                    st.error(f"Error reading CSV: {e}")

    with col_demo:
        st.write("Or load a sample dataset:")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if st.button("Breast Cancer (Clf)", key="ann_demo_clf", use_container_width=True):
                cancer = load_breast_cancer(as_frame=True)
                df_demo = cancer.frame.copy()
                st.session_state.ann_dataset = df_demo
                st.session_state.ann_dataset_name = "breast_cancer_sample.csv"
                st.session_state.ann_model = None
                st.session_state.ann_history = None
                st.session_state.ann_eval_results = None
                st.session_state.ann_pred_result = None
                st.session_state.ann_selected_features = []
                st.rerun()
        with col_d2:
            if st.button("Diabetes (Reg)", key="ann_demo_reg", use_container_width=True):
                diab = load_diabetes(as_frame=True)
                df_demo = diab.frame.copy()
                st.session_state.ann_dataset = df_demo
                st.session_state.ann_dataset_name = "diabetes_sample.csv"
                st.session_state.ann_model = None
                st.session_state.ann_history = None
                st.session_state.ann_eval_results = None
                st.session_state.ann_pred_result = None
                st.session_state.ann_selected_features = []
                st.rerun()

    df = st.session_state.ann_dataset
    if df is None or df.empty:
        st.info("👆 Please upload a CSV dataset or select a sample dataset above to configure your Neural Network.")
        return

    # Dataset Information Display
    st.markdown(f"#### 📊 Dataset Information: `{st.session_state.ann_dataset_name}`")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Name", st.session_state.ann_dataset_name)
    m2.metric("Rows (Samples)", f"{len(df):,}")
    m3.metric("Columns (Features)", f"{len(df.columns)}")
    m4.metric("Memory Usage", f"{df.memory_usage().sum() / 1024:.1f} KB")

    st.markdown("**First Several Rows Preview:**")
    st.dataframe(df.head(8), use_container_width=True)

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 2: Dataset Column Analysis
    # -----------------------------------------------------------------------
    st.subheader("🔍 2. Dataset Column Analysis")
    
    # Identify column types dynamically
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in bool_cols]
    cat_cols = [c for c in df.columns if c not in num_cols and c not in bool_cols]
    
    total_missing = int(df.isna().sum().sum())
    total_dups = int(df.duplicated().sum())

    c_met1, c_met2, c_met3, c_met4, c_met5 = st.columns(5)
    c_met1.metric("Numerical Columns", len(num_cols))
    c_met2.metric("Categorical Columns", len(cat_cols))
    c_met3.metric("Boolean Columns", len(bool_cols))
    c_met4.metric("Missing Values", f"{total_missing:,}")
    c_met5.metric("Duplicate Rows", f"{total_dups:,}")

    col_cat1, col_cat2, col_cat3 = st.columns(3)
    with col_cat1:
        st.markdown("**🔢 Numerical Columns**")
        if num_cols:
            st.code("\n".join(f"• {c} ({df[c].dtype})" for c in num_cols), language="text")
        else:
            st.caption("None")
    with col_cat2:
        st.markdown("**🏷️ Categorical Columns**")
        if cat_cols:
            st.code("\n".join(f"• {c} ({df[c].dtype})" for c in cat_cols), language="text")
        else:
            st.caption("None")
    with col_cat3:
        st.markdown("**🔘 Boolean Columns**")
        if bool_cols:
            st.code("\n".join(f"• {c} ({df[c].dtype})" for c in bool_cols), language="text")
        else:
            st.caption("None")

    with st.expander("📋 Detailed Column Schema & Unique Value Counts", expanded=False):
        col_type_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Category": [
                "Numerical" if c in num_cols else ("Boolean" if c in bool_cols else "Categorical")
                for c in df.columns
            ],
            "Non-Null Count": [int(df[c].count()) for c in df.columns],
            "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
            "Unique Values": [int(df[c].nunique()) for c in df.columns],
        })
        st.dataframe(col_type_df, use_container_width=True)

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 3: Problem Configuration & Target Selection
    # -----------------------------------------------------------------------
    st.subheader("⚙️ 3. Problem Configuration & Target Selection")
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        st.markdown("**What type of ANN problem are you solving?**")
        problem_type = st.radio(
            "Problem Type",
            options=["Classification", "Regression"],
            horizontal=True,
            help="Choose Classification for categorical/discrete outcomes, or Regression for continuous numerical outcomes.",
            key="ann_problem_type_radio"
        )
        st.session_state.ann_problem_type = problem_type

    with col_p2:
        st.markdown("**Select Target Column (`y`)**")
        default_target_idx = len(df.columns) - 1
        target_col = st.selectbox(
            "Target Column",
            options=df.columns.tolist(),
            index=default_target_idx,
            help="The chosen column will become the target output (y) for the Neural Network.",
            key="ann_target_selectbox"
        )
        st.session_state.ann_target_col = target_col

    # Feature Selection (Target Excluded)
    avail_feats = [c for c in df.columns if c != target_col]
    if not avail_feats:
        st.error("No input features remaining after selecting target column.")
        return

    # -----------------------------------------------------------------------
    # Step 4: Input Feature Selection
    # -----------------------------------------------------------------------
    st.markdown("#### Select Input Features")
    col_f_btn1, col_f_btn2, _ = st.columns([1.2, 1.2, 3])
    with col_f_btn1:
        if st.button("☑️ Select All", key="ann_sel_all_feats", use_container_width=True):
            st.session_state.ann_selected_features = avail_feats
            st.rerun()
    with col_f_btn2:
        if st.button("⬜ Clear All", key="ann_clear_all_feats", use_container_width=True):
            st.session_state.ann_selected_features = []
            st.rerun()

    # Default features selection
    if not st.session_state.ann_selected_features or not any(f in avail_feats for f in st.session_state.ann_selected_features):
        st.session_state.ann_selected_features = avail_feats

    selected_feats = st.multiselect(
        "Select columns to use as input features (target is automatically excluded):",
        options=avail_feats,
        default=[f for f in st.session_state.ann_selected_features if f in avail_feats],
        key="ann_feats_multiselect"
    )
    st.session_state.ann_selected_features = selected_feats

    if not selected_feats:
        st.warning("⚠️ Please select at least one input feature to design the ANN.")
        return

    # -----------------------------------------------------------------------
    # Auto-detect and warn about high-cardinality categorical columns (>100 unique values).
    # These are dropped from feature selection to avoid OOM in OneHotEncoder.
    # -----------------------------------------------------------------------
    MAX_CAT_CARDINALITY = 100
    _cat_dtypes = ["object", "category", "bool"]
    hi_card_cols = [
        c for c in selected_feats
        if (df[c].dtype == "object" or str(df[c].dtype) in _cat_dtypes)
        and df[c].nunique() > MAX_CAT_CARDINALITY
    ]
    safe_feats = [c for c in selected_feats if c not in hi_card_cols]

    if hi_card_cols:
        st.warning(
            f"⚠️ **High-Cardinality Columns Detected** — The following selected feature(s) have more than "
            f"{MAX_CAT_CARDINALITY} unique categorical values and were **automatically excluded** to prevent "
            f"memory overflow during One-Hot Encoding:\n\n"
            + "\n".join(f"• `{c}` ({df[c].nunique():,} unique values)" for c in hi_card_cols)
            + "\n\nTip: Remove these ID / free-text columns from your feature selection above."
        )
    if not safe_feats:
        st.error("❌ No valid features remain after filtering high-cardinality columns. Please select different features.")
        return

    # Determine Output Layer Architecture based on Target
    valid_df = df.dropna(subset=[target_col])
    target_series = valid_df[target_col]

    if problem_type == "Classification":
        n_classes = int(target_series.nunique())
        if n_classes <= 2:
            out_dim = 1
            out_act = "sigmoid"
            loss_name = "Binary Crossentropy"
            out_desc = "Binary Classification (1 neuron, Sigmoid)"
        else:
            out_dim = n_classes
            out_act = "softmax"
            loss_name = f"Sparse Categorical Crossentropy ({n_classes} classes)"
            out_desc = f"Multi-Class Classification ({n_classes} neurons, Softmax)"
    else:
        out_dim = 1
        out_act = "linear"
        loss_name = "Mean Squared Error (MSE)"
        out_desc = "Regression (1 neuron, Linear)"

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 5: Interactive ANN Architecture Builder
    # -----------------------------------------------------------------------
    st.subheader("🏗️ 4. Interactive ANN Architecture Builder")

    # Layer Management
    col_add, _ = st.columns([2, 4])
    with col_add:
        if st.button("➕ Add Hidden Layer", key="ann_add_layer_btn", use_container_width=True, type="secondary"):
            last_neurons = st.session_state.ann_layers[-1]["neurons"] if st.session_state.ann_layers else 64
            new_neurons = max(8, last_neurons // 2)
            st.session_state.ann_layers.append({"neurons": new_neurons, "activation": "relu", "dropout": 0.0})
            st.rerun()

    st.markdown("##### 🧱 Configured Hidden Layers")
    
    layers_to_remove = []
    for idx, layer_dict in enumerate(st.session_state.ann_layers):
        l_col0, l_col1, l_col2, l_col3 = st.columns([1.2, 1.8, 1.8, 1.0])
        with l_col0:
            st.markdown(f"**Hidden Layer {idx + 1}**")
        with l_col1:
            neuron_val = st.number_input(
                f"Neurons (Layer {idx + 1})",
                min_value=1,
                max_value=2048,
                value=int(layer_dict["neurons"]),
                step=8,
                key=f"ann_layer_neurons_{idx}"
            )
            st.session_state.ann_layers[idx]["neurons"] = neuron_val
        with l_col2:
            # User specified activations: ReLU and Sigmoid
            act_options = ["ReLU", "Sigmoid"]
            current_act = str(layer_dict.get("activation", "relu")).capitalize()
            act_idx = act_options.index(current_act) if current_act in act_options else 0
            act_val = st.selectbox(
                f"Activation (Layer {idx + 1})",
                options=act_options,
                index=act_idx,
                key=f"ann_layer_act_{idx}"
            )
            st.session_state.ann_layers[idx]["activation"] = act_val.lower()
        with l_col3:
            st.write("")
            st.write("")
            if len(st.session_state.ann_layers) > 1:
                if st.button("🗑️ Remove", key=f"ann_rem_btn_{idx}", use_container_width=True):
                    layers_to_remove.append(idx)

    if layers_to_remove:
        for idx in sorted(layers_to_remove, reverse=True):
            st.session_state.ann_layers.pop(idx)
        st.rerun()

    # Output Layer Display
    st.info(
        f"🎯 **Output Layer (Auto-configured)**: `{out_dim}` Neuron{'s' if out_dim > 1 else ''} | "
        f"Activation: `{out_act.upper()}` | Loss Function: `{loss_name}` ({out_desc})"
    )

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 6: Hyperparameters & Training Configuration
    # -----------------------------------------------------------------------
    st.subheader("⚡ 5. Hyperparameters & Optimizer Configuration")
    col_h1, col_h2, col_h3, col_h4 = st.columns(4)

    with col_h1:
        # User specified optimizers: Adam and SGD
        opt_options = ["Adam", "SGD"]
        selected_opt = st.selectbox(
            "Optimizer",
            options=opt_options,
            index=0,
            key="ann_opt_select"
        ).lower()

    with col_h2:
        learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.00001,
            max_value=0.5,
            value=0.001,
            step=0.0005,
            format="%.5f",
            key="ann_lr_input"
        )

    with col_h3:
        epochs = st.slider(
            "Epochs",
            min_value=5,
            max_value=150,
            value=30,
            step=5,
            key="ann_epochs_slider"
        )

    with col_h4:
        batch_size = st.selectbox(
            "Batch Size",
            options=[8, 16, 32, 64, 128, 256],
            index=2,
            key="ann_batch_select"
        )

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 7: Architecture Preview, Parameter Table & Keras Summary
    # -----------------------------------------------------------------------
    st.subheader("📋 6. Architecture Preview & Parameter Analysis")

    # Estimate input dimension after preprocessor transformation.
    # safe_feats already excludes high-cardinality columns (computed right after feature selection above).
    sample_prep_df = df[safe_feats].copy()
    dummy_prep = build_preprocessor(sample_prep_df)
    dummy_transformed = dummy_prep.fit_transform(sample_prep_df)
    estimated_input_dim = dummy_transformed.shape[1]



    # Calculate parameter counts
    arch_table = calculate_architecture_table(
        input_dim=estimated_input_dim,
        hidden_layers=st.session_state.ann_layers,
        output_dim=out_dim,
        output_activation=out_act,
    )
    total_params = int(arch_table["Parameters"].sum())

    # Visual Architecture Summary Diagram
    arch_chain = f"Input ({estimated_input_dim} features) ➔ " + " ➔ ".join(
        [f"Dense({l['neurons']}, {l['activation'].upper()})" for l in st.session_state.ann_layers]
    ) + f" ➔ Output({out_dim}, {out_act.upper()})"
    
    st.markdown(f"**Architecture Flow**: `{arch_chain}`")

    st.markdown("**Layer-by-Layer Architecture Table**")
    st.dataframe(arch_table, use_container_width=True)
    p_c1, p_c2, p_c3 = st.columns(3)
    p_c1.metric("Total Parameters", f"{total_params:,}")
    p_c2.metric("Trainable Parameters", f"{total_params:,}")
    p_c3.metric("Non-Trainable", "0")

    # Build Keras Model in preview mode to show official Keras Summary
    try:
        preview_model = build_custom_ann_model(
            input_dim=estimated_input_dim,
            hidden_layers=st.session_state.ann_layers,
            output_dim=out_dim,
            output_activation=out_act,
            optimizer_name=selected_opt,
            learning_rate=learning_rate,
            problem_type=problem_type.lower(),
        )
        with st.expander("🔍 View Official Keras Model Summary", expanded=False):
            keras_summary_txt = get_keras_model_summary_text(preview_model)
            st.code(keras_summary_txt, language="text")
    except Exception as e:
        st.caption(f"Keras summary preview unavailable: {e}")

    st.write("---")

    # -----------------------------------------------------------------------
    # Step 8: Model Training
    # -----------------------------------------------------------------------
    st.subheader("🚀 7. Model Training")

    # Display configured summary before training
    st.markdown(
        f"**Ready to train with:** Architecture: `{arch_chain}` | Optimizer: `{selected_opt.upper()}` | "
        f"Learning Rate: `{learning_rate}` | Epochs: `{epochs}` | Batch Size: `{batch_size}` | Validation Split: `20%`"
    )

    if st.button("🚀 Train ANN Model", type="primary", use_container_width=True, key="ann_train_button"):
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        status_text.info("⚙️ Preprocessing dataset & building neural network...")

        def update_progress(current_epoch: int, total_epochs: int, logs: dict):
            progress_ratio = min(1.0, current_epoch / total_epochs)
            progress_bar.progress(progress_ratio)
            loss_val = logs.get("loss", 0.0)
            val_loss_val = logs.get("val_loss", 0.0)
            acc_val = logs.get("accuracy") or logs.get("mae") or 0.0
            status_text.text(
                f"Epoch {current_epoch}/{total_epochs} — Loss: {loss_val:.4f} | Val Loss: {val_loss_val:.4f} | Metric: {acc_val:.4f}"
            )

        try:
            # 1. Prepare raw data splits and target encoding
            # Use safe_feats (high-cardinality columns already excluded) to avoid OOM
            X_raw, y_raw, (X_train_raw, X_test_raw, y_train_raw, y_test_raw), label_enc = prepare_data(
                df=df,
                target_column=target_col,
                feature_columns=safe_feats,
                problem_type=problem_type.lower(),
                test_size=0.2,
                random_state=42,
            )

            # 2. Build and fit preprocessing pipeline on training features only
            preprocessor = build_preprocessor(X_train_raw)
            X_train_proc = preprocessor.fit_transform(X_train_raw)
            X_test_proc = preprocessor.transform(X_test_raw)

            if hasattr(X_train_proc, "toarray"):
                X_train_proc = X_train_proc.toarray()
            if hasattr(X_test_proc, "toarray"):
                X_test_proc = X_test_proc.toarray()

            # 3. Validation split from training data (80% train / 20% validation)
            strat_val = y_train_raw.values if (problem_type == "Classification" and len(np.unique(y_train_raw.values)) > 1) else None
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train_proc,
                y_train_raw.values,
                test_size=0.2,
                random_state=42,
                stratify=strat_val,
            )

            # 4. Build dynamic model
            input_dim = X_tr.shape[1]
            model = build_custom_ann_model(
                input_dim=input_dim,
                hidden_layers=st.session_state.ann_layers,
                output_dim=out_dim,
                output_activation=out_act,
                optimizer_name=selected_opt,
                learning_rate=learning_rate,
                problem_type=problem_type.lower(),
            )

            # 5. Train with progress updates
            model, history_dict = train_custom_ann(
                model=model,
                X_train=X_tr,
                y_train=y_tr,
                X_val=X_val,
                y_val=y_val,
                epochs=epochs,
                batch_size=batch_size,
                progress_callback=update_progress,
            )

            # 6. Evaluate on held-out test partition
            target_names = [str(c) for c in label_enc.classes_] if label_enc is not None else None
            eval_metrics = evaluate_custom_ann(
                model=model,
                X_test=X_test_proc,
                y_test=y_test_raw.values,
                problem_type=problem_type.lower(),
                target_names=target_names,
            )

            # 7. Save model to disk
            save_dir = Path("models/deep_learning")
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save(save_dir / "custom_ann_model.keras")

            # 8. Persist in session state
            st.session_state.ann_model = model
            st.session_state.ann_history = history_dict
            st.session_state.ann_preprocessor = preprocessor
            st.session_state.ann_label_encoder = label_enc
            st.session_state.ann_feature_names = list(X_raw.columns)
            st.session_state.ann_eval_results = eval_metrics
            st.session_state.ann_pred_result = None

            progress_bar.progress(1.0)
            status_text.success("✅ Neural Network model successfully trained and evaluated!")
        except Exception as train_err:
            import traceback
            tb = traceback.format_exc()
            st.error(f"ANN training failed: {train_err}\n\n```\n{tb}\n```")

    # -----------------------------------------------------------------------
    # Step 9: Training & Validation History Graphs
    # -----------------------------------------------------------------------
    if st.session_state.ann_history is not None and st.session_state.ann_eval_results is not None:
        history = st.session_state.ann_history
        eval_metrics = st.session_state.ann_eval_results

        st.write("---")
        st.subheader("📈 8. Training & Validation Learning Curves")

        fig_curves, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        epochs_range = range(1, len(history["loss"]) + 1)

        # Loss Curve
        ax1.plot(epochs_range, history["loss"], label="Training Loss", color="#EF4444", lw=2)
        if "val_loss" in history:
            ax1.plot(epochs_range, history["val_loss"], label="Validation Loss", color="#3B82F6", lw=2, linestyle="--")
        ax1.set_title("Training vs Validation Loss Across Epochs", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch", fontsize=9)
        ax1.set_ylabel("Loss", fontsize=9)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Metric Curve
        if problem_type == "Classification" and "accuracy" in history:
            ax2.plot(epochs_range, history["accuracy"], label="Training Accuracy", color="#10B981", lw=2)
            if "val_accuracy" in history:
                ax2.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy", color="#8B5CF6", lw=2, linestyle="--")
            ax2.set_title("Training vs Validation Accuracy Across Epochs", fontsize=11, fontweight="bold")
            ax2.set_ylabel("Accuracy", fontsize=9)
        else:
            metric_key = "mae" if "mae" in history else "loss"
            ax2.plot(epochs_range, history[metric_key], label=f"Training {metric_key.upper()}", color="#10B981", lw=2)
            if f"val_{metric_key}" in history:
                ax2.plot(epochs_range, history[f"val_{metric_key}"], label=f"Validation {metric_key.upper()}", color="#8B5CF6", lw=2, linestyle="--")
            ax2.set_title(f"Training vs Validation {metric_key.upper()} Across Epochs", fontsize=11, fontweight="bold")
            ax2.set_ylabel(metric_key.upper(), fontsize=9)

        ax2.set_xlabel("Epoch", fontsize=9)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_curves)
        plt.close(fig_curves)

        st.write("---")

        # -------------------------------------------------------------------
        # Step 10: Test Set Evaluation & Visualizations
        # -------------------------------------------------------------------
        st.subheader("📊 9. Test Set Evaluation & Diagnostic Visuals")

        if problem_type == "Classification":
            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Test Accuracy", f"{eval_metrics['accuracy'] * 100:.2f}%")
            em2.metric("Precision (Weighted)", f"{eval_metrics['precision']:.4f}")
            em3.metric("Recall (Weighted)", f"{eval_metrics['recall']:.4f}")
            em4.metric("F1-Score (Weighted)", f"{eval_metrics['f1_score']:.4f}")

            col_cm, col_cr = st.columns([1, 1.2])
            with col_cm:
                st.markdown("**Confusion Matrix Heatmap**")
                if "confusion_matrix" in eval_metrics:
                    cm = np.array(eval_metrics["confusion_matrix"])
                    if st.session_state.ann_label_encoder is not None:
                        label_names = [str(c) for c in st.session_state.ann_label_encoder.classes_]
                    else:
                        label_names = [f"Class {i}" for i in range(len(cm))]
                    
                    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.2))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax_cm)
                    ax_cm.set_xlabel("Predicted Label", fontsize=9)
                    ax_cm.set_ylabel("True Label", fontsize=9)
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    plt.close(fig_cm)

            with col_cr:
                st.markdown("**Classification Report Table**")
                if "classification_report" in eval_metrics:
                    rep_df = pd.DataFrame(eval_metrics["classification_report"]).transpose()
                    st.dataframe(rep_df, use_container_width=True)
                    if eval_metrics.get("roc_auc") is not None:
                        st.info(f"🏆 **ROC-AUC Score**: `{eval_metrics['roc_auc']:.4f}`")
        else:
            rm1, rm2, rm3, rm4 = st.columns(4)
            rm1.metric("R² Score", f"{eval_metrics['r2_score']:.4f}")
            rm2.metric("MAE", f"{eval_metrics['mae']:.4f}")
            rm3.metric("MSE", f"{eval_metrics['mse']:.4f}")
            rm4.metric("RMSE", f"{eval_metrics['rmse']:.4f}")

            # Regression Visualizations
            col_reg1, col_reg2 = st.columns(2)
            y_true_vals = np.array(eval_metrics["y_test"])
            y_pred_vals = np.array(eval_metrics["y_pred"])

            with col_reg1:
                st.markdown("**Actual vs Predicted Plot**")
                fig_act, ax_act = plt.subplots(figsize=(5, 4.2))
                ax_act.scatter(y_true_vals, y_pred_vals, color="#3B82F6", alpha=0.6, edgecolors="k", s=30)
                min_v = min(float(np.min(y_true_vals)), float(np.min(y_pred_vals)))
                max_v = max(float(np.max(y_true_vals)), float(np.max(y_pred_vals)))
                ax_act.plot([min_v, max_v], [min_v, max_v], color="#EF4444", lw=2, linestyle="--", label="Ideal Fit (y = x)")
                ax_act.set_xlabel("Actual Target Values", fontsize=9)
                ax_act.set_ylabel("Predicted Values", fontsize=9)
                ax_act.legend()
                ax_act.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_act)
                plt.close(fig_act)

            with col_reg2:
                st.markdown("**Residuals Distribution Plot**")
                residuals = np.array(eval_metrics["residuals"])
                fig_res, ax_res = plt.subplots(figsize=(5, 4.2))
                ax_res.scatter(y_pred_vals, residuals, color="#10B981", alpha=0.6, edgecolors="k", s=30)
                ax_res.axhline(0, color="#EF4444", lw=2, linestyle="--")
                ax_res.set_xlabel("Predicted Values", fontsize=9)
                ax_res.set_ylabel("Residuals (Actual - Predicted)", fontsize=9)
                ax_res.grid(True, alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig_res)
                plt.close(fig_res)

        st.write("---")

        # -------------------------------------------------------------------
        # Step 11: Live Prediction on New Inputs
        # -------------------------------------------------------------------
        st.subheader("🔮 10. Live Prediction")

        st.markdown("##### 📝 Feature Input Form")
        ann_pred_inputs = {}
        input_cols = st.columns(min(3, max(1, len(st.session_state.ann_feature_names))))

        for idx, feat in enumerate(st.session_state.ann_feature_names):
            with input_cols[idx % len(input_cols)]:
                series = df[feat].dropna()
                if pd.api.types.is_numeric_dtype(series):
                    min_v = float(series.min()) if not series.empty else 0.0
                    max_v = float(series.max()) if not series.empty else 100.0
                    default_v = float(series.median()) if not series.empty else 0.0
                    if pd.api.types.is_integer_dtype(series):
                        ann_pred_inputs[feat] = st.number_input(
                            f"Enter {feat}:",
                            value=int(default_v),
                            step=1,
                            key=f"ann_pred_in_{feat}"
                        )
                    else:
                        step_val = max(0.01, round((max_v - min_v) / 100, 2)) if max_v > min_v else 0.1
                        ann_pred_inputs[feat] = st.number_input(
                            f"Enter {feat}:",
                            value=float(default_v),
                            step=step_val,
                            format="%.4f" if step_val < 0.1 else "%.2f",
                            key=f"ann_pred_in_{feat}"
                        )
                elif pd.api.types.is_bool_dtype(series):
                    ann_pred_inputs[feat] = st.selectbox(
                        f"Select {feat}:",
                        options=[True, False],
                        key=f"ann_pred_in_{feat}"
                    )
                else:
                    unique_vals = series.unique().tolist()
                    if not unique_vals:
                        unique_vals = ["Default"]
                    ann_pred_inputs[feat] = st.selectbox(
                        f"Select {feat}:",
                        options=unique_vals,
                        key=f"ann_pred_in_{feat}"
                    )

        st.write("")
        if st.button(f"🔮 Predict {target_col} with ANN", type="primary", use_container_width=True, key="ann_pred_submit_btn"):
            try:
                prediction_res = predict_custom_ann_single(
                    model=st.session_state.ann_model,
                    input_dict=ann_pred_inputs,
                    feature_names=st.session_state.ann_feature_names,
                    preprocessor=st.session_state.ann_preprocessor,
                    problem_type=problem_type.lower(),
                    label_encoder=st.session_state.ann_label_encoder,
                )
                st.session_state.ann_pred_result = prediction_res
            except Exception as pred_err:
                st.error(f"ANN Prediction failed: {pred_err}")

        # Display Live Prediction Output
        if st.session_state.ann_pred_result is not None:
            p_res = st.session_state.ann_pred_result
            st.markdown("### 🎯 ANN Prediction Result")
            
            if problem_type == "Classification":
                st.success(f"### Predicted `{target_col}`: **{p_res['prediction']}**")
                
                probs = p_res.get("probabilities", {})
                if probs:
                    st.markdown("#### Class Confidence Probabilities:")
                    prob_cols = st.columns(min(4, len(probs)))
                    for p_idx, (cls_name, prob_val) in enumerate(probs.items()):
                        with prob_cols[p_idx % len(prob_cols)]:
                            st.metric(label=f"Class: {cls_name}", value=f"{prob_val}%")
                            st.progress(min(1.0, prob_val / 100.0))
            else:
                st.success(f"### Predicted `{target_col}`: **{p_res['prediction']:,.4f}**")


# ---------------------------------------------------------------------------
# 🔢 CNN PAGE
# ---------------------------------------------------------------------------
def show_cnn():
    st.title("🔢 Convolutional Neural Network (CNN)")
    st.write("---")
    
    col1, col2 = st.columns([1.2, 2])
    
    with col1:
        st.subheader("Interactive Digit Prediction")
        
        # Load test model
        model = load_cnn_model()
        if model is None:
            st.error("CNN Model file `models/deep_learning/cnn_model.keras` not found on disk.")
        else:
            st.success("CNN Model loaded successfully.")
            
            # Select test index
            X_test, y_test = get_mnist_data()
            idx = st.number_input("Select MNIST Test Image Index (0-9999)", min_value=0, max_value=9999, value=42)
            
            img_sample = X_test[idx]
            true_label = int(y_test[idx])
            
            # Display image
            fig, ax = plt.subplots(figsize=(2.5, 2.5))
            ax.imshow(img_sample.squeeze(), cmap="gray")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)
            
            # Predict
            if st.button("Predict Digit"):
                res = predict_image(model, img_sample)
                st.markdown(f"**Predicted Class**: `{res['predicted_class']}`")
                st.markdown(f"**True Label**: `{true_label}`")
                st.markdown(f"**Confidence**: `{res['confidence']:.2%}`")
                
                # Probabilities chart
                prob_df = pd.DataFrame({
                    "Digit": list(range(10)),
                    "Probability": res["probabilities"]
                })
                st.bar_chart(prob_df, x="Digit", y="Probability")
                
    with col2:
        st.subheader("Augmentation & Training Evaluation Reports")
        
        # Show augmentation comparison metrics
        comp_csv = Path("reports/deep_learning/cnn_augmentation_comparison.csv")
        if comp_csv.exists():
            st.markdown("**CNN Training & Test Comparison (No Aug VS Aug)**")
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
            
        # Display figures
        cnn_dir = Path("reports/deep_learning/cnn")
        if cnn_dir.exists():
            t1, t2 = st.tabs(["📈 Comparison Chart", "🖼️ Dataset Samples & Confusion Matrix"])
            with t1:
                comp_bar = cnn_dir / "mnist_augmentation_comparison.png"
                if comp_bar.exists():
                    st.image(str(comp_bar), use_container_width=True)
            with t2:
                samples = cnn_dir / "mnist_sample_images.png"
                confusion = cnn_dir / "mnist_confusion_matrix.png"
                if samples.exists():
                    st.markdown("**MNIST Dataset Samples**")
                    st.image(str(samples), use_container_width=True)
                if confusion.exists():
                    st.markdown("**MNIST Confusion Matrix**")
                    st.image(str(confusion), use_container_width=True)

# ---------------------------------------------------------------------------
# 🚗 VEHICLE DETECTION PAGE
# ---------------------------------------------------------------------------
def show_vehicle_detection():
    st.title("🚗 Vehicle Detection")
    st.write("---")
    
    # Safe Model Initialization
    processor = None
    try:
        processor = VehicleProcessor()
    except FileNotFoundError as e:
        st.error(f"YOLOv3 Model files are missing or could not be found. Detailed path error: {e}")
        st.warning(
            "Please ensure the following files are located in your models directory:\n"
            "* `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/yolov3.cfg`\n"
            "* `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/yolov3.weights`\n"
            "* `FA23-BCS-481(vehicle_monitoring_project)/vehicle_monitoring_project/models/coco.names`"
        )
        return
        
    input_mode = st.selectbox("Select Input Mode", ["Upload Image", "Upload Video", "Webcam"])
    
    if input_mode == "Upload Image":
        uploaded_image = st.file_uploader("Choose Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
        if uploaded_image is not None:
            file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            with st.spinner("Detecting vehicles..."):
                res = processor.process_image(img)
                
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Annotated Image")
                # Convert BGR to RGB for streamlit
                annotated_rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, use_container_width=True)
            with col2:
                st.subheader("Detection Summary")
                st.metric("Total Detections", res.total_detections)
                
                # Show summary
                st.write("**Vehicle Detections**")
                for key, val in res.summary.items():
                    st.write(f"- {key.capitalize()}: {val}")
                    
                # Show complete results table
                if res.total_detections > 0:
                    st.write("---")
                    st.write("**Detections Details**")
                    det_list = []
                    for d in res.detections:
                        det_list.append({
                            "Class": d.class_name,
                            "Confidence": f"{d.confidence:.2%}",
                            "Bounding Box (X, Y, W, H)": f"({d.bbox.x}, {d.bbox.y}, {d.bbox.width}, {d.bbox.height})"
                        })
                    st.dataframe(pd.DataFrame(det_list), use_container_width=True)

    elif input_mode == "Upload Video":
        uploaded_video = st.file_uploader("Choose Video (MP4, AVI)", type=["mp4", "avi"])
        if uploaded_video is not None:
            # Save uploaded video to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
                temp_file.write(uploaded_video.read())
                temp_filepath = temp_file.name
                
            st.info("Video loaded successfully. Press start to process frame-by-frame.")
            
            start_btn = st.button("Start Processing")
            stop_btn = st.button("Stop Processing")
            
            if start_btn:
                cap = cv2.VideoCapture(temp_filepath)
                frame_placeholder = st.empty()
                status_placeholder = st.empty()
                
                while cap.isOpened():
                    grabbed, frame = cap.read()
                    if not grabbed or frame is None:
                        break
                        
                    res = processor.process_frame(frame)
                    frame_rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB")
                    
                    status_placeholder.text(
                        f"Current Detections: {res.total_detections} vehicles. "
                        f"Summary: {', '.join(f'{k}: {v}' for k, v in res.summary.items() if v > 0)}"
                    )
                    
                cap.release()
                if Path(temp_filepath).exists():
                    Path(temp_filepath).unlink()
                st.success("Video processed completely.")

    elif input_mode == "Webcam":
        st.info("OpenCV Webcam mode. Connect a camera and press Start.")
        start_webcam = st.button("Start Webcam")
        stop_webcam = st.button("Stop Webcam")
        
        if start_webcam:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Unable to open Webcam. Please check your camera settings.")
                cap.release()
            else:
                frame_placeholder = st.empty()
                status_placeholder = st.empty()
                
                while cap.isOpened():
                    grabbed, frame = cap.read()
                    if not grabbed or frame is None:
                        break
                        
                    res = processor.process_frame(frame)
                    frame_rgb = cv2.cvtColor(res.annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(frame_rgb, channels="RGB")
                    status_placeholder.text(
                        f"Active Detections: {res.total_detections} vehicles. "
                        f"Summary: {', '.join(f'{k}: {v}' for k, v in res.summary.items() if v > 0)}"
                    )
                cap.release()

# ---------------------------------------------------------------------------
# 📊 CHART ANALYSIS PAGE
# ---------------------------------------------------------------------------
def plot_reconstructed_chart(categories, values, title):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    y_pos = range(len(categories))
    ax.barh(y_pos, values, color="#2a9d8f", edgecolor="#264653", height=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Values", fontsize=9)
    ax.set_title(f"Reconstructed: {title or 'Chart Data'}", fontsize=11, fontweight="bold", pad=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def show_chart_analysis():
    st.title("📊 Chart Analysis")
    st.write("---")

    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="Cutoff value below which a prediction is marked as 'uncertain'."
    )
    
    uploaded_file = st.file_uploader(
        "Upload Chart (PNG, JPG, JPEG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"]
    )
    
    if uploaded_file is not None:
        if st.session_state.active_chart_name != uploaded_file.name:
            st.session_state.active_chart_name = uploaded_file.name
            st.session_state.active_chart_image = Image.open(uploaded_file).convert("RGB")
            st.session_state.active_chart_prediction = None
            st.session_state.active_chart_extraction = None
            
        pil_image = st.session_state.active_chart_image
        
        col1, col2 = st.columns([1, 1.2])
        
        with col1:
            st.subheader("Original Image")
            st.image(pil_image, use_container_width=True)
            
        with col2:
            service = get_chart_service()
            
            if st.session_state.active_chart_prediction is None:
                with st.spinner("Analyzing and parsing text elements..."):
                    # Save PIL to temp file for processing
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        pil_image.save(tmp_file.name)
                        tmp_filepath = Path(tmp_file.name)
                    try:
                        res = service.analyze_chart(tmp_filepath, confidence_threshold=threshold)
                        st.session_state.active_chart_prediction = res["prediction"]
                        st.session_state.active_chart_extraction = res["extraction"]
                    finally:
                        if tmp_filepath.exists():
                            tmp_filepath.unlink()
                            
            prediction = st.session_state.active_chart_prediction
            extraction = st.session_state.active_chart_extraction
            
            if prediction:
                st.subheader("Classification Outcome")
                raw_type = prediction["chart_type"]
                confidence = prediction["confidence"]
                display_type = DISPLAY_NAMES.get(raw_type, raw_type)
                
                st.markdown(f"**Chart Type**: `{display_type}`")
                st.markdown(f"**Confidence**: `{confidence:.1%}`")
                
                if raw_type == "uncertain":
                    st.warning("⚠️ Prediction is Uncertain: The confidence is below the configured threshold.")
                else:
                    st.success("✅ High Confidence Prediction")
                    
                st.write("---")
                st.subheader("OCR Metadata Extracted")
                st.markdown(f"**Title**: `{extraction.get('title') or 'Not detected'}`")
                st.markdown(f"**X Axis**: `{extraction.get('x_axis_label') or 'Not detected'}`")
                st.markdown(f"**Y Axis**: `{extraction.get('y_axis_label') or 'Not detected'}`")
                if extraction.get("legend"):
                    st.markdown(f"**Legends/Series**: `{', '.join(extraction['legend'])}`")
                    
        # Extracted Data & Reconstructions (Horizontal Layout)
        st.write("---")
        if extraction:
            st.subheader("Extracted Dataset Values")
            
            # Show warnings
            warnings = extraction.get("warnings", [])
            for w in warnings:
                st.warning(f"⚠️ Warning: {w}")
                
            categories = extraction.get("categories", [])
            values = extraction.get("values")
            stats = extraction.get("statistics")
            
            if values:
                col_df, col_plot = st.columns(2)
                with col_df:
                    val_df = pd.DataFrame({
                        "Category": categories,
                        "Value": values
                    })
                    st.dataframe(val_df, use_container_width=True)
                    
                    if stats:
                        st.write("---")
                        st.markdown("**Core Statistics**")
                        stat_col1, stat_col2 = st.columns(2)
                        with stat_col1:
                            st.metric("Max Value", f"{stats['maximum']['value']}", f"Category: {stats['maximum']['category']}")
                            st.metric("Min Value", f"{stats['minimum']['value']}", f"Category: {stats['minimum']['category']}", delta_color="inverse")
                        with stat_col2:
                            st.metric("Mean Average", f"{stats['mean']:.2f}")
                            st.metric("Sum Total", f"{stats['total']}")
                            
                with col_plot:
                    st.markdown("**Chart Plot Reconstruction**")
                    plot_reconstructed_chart(categories, values, extraction.get("title"))
            else:
                st.info("Numerical values could not be reliably extracted from this chart.")
    else:
        st.info("Please upload a chart image to start analyzing.")


# ---------------------------------------------------------------------------
# 🤖 STANDALONE AI CHATBOT PAGE
# ---------------------------------------------------------------------------
def show_chatbot():
    st.title("💬 AI Chatbot")
    st.write("---")

    # Connection Status & Control Bar
    col_status, col_btn_test, col_btn_clear = st.columns([3, 1.2, 1.2])

    with col_status:
        # Cache or fetch connection status
        if st.session_state.chatbot_ollama_status is None:
            st.session_state.chatbot_ollama_status = test_ollama_connection()
        
        status = st.session_state.chatbot_ollama_status
        if status.get("connected") and status.get("model_available"):
            st.success(f"🟢 **Ollama Connected** — Model: `{CHATBOT_MODEL_NAME}` (Online)")
        elif status.get("connected") and not status.get("model_available"):
            st.warning(f"🟡 **Ollama Running**, but model `{CHATBOT_MODEL_NAME}` is missing. Run `ollama pull {CHATBOT_MODEL_NAME}`")
        else:
            err_msg = status.get("error") or "Ollama is not running. Please start Ollama (`ollama serve`)."
            st.error(f"🔴 **Offline**: {err_msg}")

    with col_btn_test:
        if st.button("🔄 Test Connection", use_container_width=True, help="Test connection to local Ollama instance"):
            st.session_state.chatbot_ollama_status = test_ollama_connection()
            st.rerun()

    with col_btn_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True, help="Clear conversation history"):
            st.session_state.chatbot_history = []
            st.rerun()

    st.write("---")

    if not st.session_state.chatbot_history:
        with st.chat_message("assistant"):
            st.write("Hello! How can I help you today?")

    # Display existing chat messages
    for msg in st.session_state.chatbot_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat Input
    if user_input := st.chat_input("Type your message here..."):
        # Append user message
        st.session_state.chatbot_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Assistant is thinking..."):
                try:
                    response_text = chatbot_chat(
                        user_message=user_input,
                        conversation_history=st.session_state.chatbot_history[:-1]
                    )
                    st.write(response_text)
                    st.session_state.chatbot_history.append({"role": "assistant", "content": response_text})
                except EmptyMessageError:
                    st.warning("Please enter a message.")
                except OllamaConnectionError as e:
                    st.error(f"⚠️ {str(e)}")
                    st.info("Tip: Start Ollama in your terminal using `ollama serve` and ensure `llama3.2` is pulled (`ollama pull llama3.2`).")
                except OllamaTimeoutError as e:
                    st.error(f"⏳ {str(e)}")
                except OllamaModelError as e:
                    st.error(f"❌ {str(e)}")
                except ChatbotError as e:
                    st.error(f"❌ Error: {str(e)}")
                except Exception as e:
                    st.error("An unexpected error occurred while communicating with the AI Assistant.")


# ---------------------------------------------------------------------------
# 🧠 RAG PROJECT KNOWLEDGE CHATBOT PAGE
# ---------------------------------------------------------------------------
def show_rag_chatbot():
    st.title("🧠 RAG Chatbot")
    st.write("---")

    # ---- Connection status bar ----
    col_status, col_rebuild, col_clear = st.columns([3, 1.2, 1.2])

    with col_status:
        if st.session_state.rag_ollama_status is None:
            st.session_state.rag_ollama_status = test_rag_ollama_status()
        status = st.session_state.rag_ollama_status
        if status.get("connected") and status.get("model_available"):
            st.success(f"🟢 **Ollama Connected** — Model: `{CHATBOT_MODEL_NAME}` (Online)")
        elif status.get("connected"):
            st.warning(f"🟡 **Ollama Running**, but model `{CHATBOT_MODEL_NAME}` not found. Run `ollama pull {CHATBOT_MODEL_NAME}`.")
        else:
            st.error(f"🔴 **Offline**: {status.get('error', 'Ollama not running.')}")

    with col_rebuild:
        if st.button("🔨 Rebuild Index", use_container_width=True, help="Re-ingest project docs and rebuild FAISS vector index"):
            with st.spinner("Rebuilding knowledge base …"):
                try:
                    build_knowledge_base(force=True)
                    st.success("Knowledge base rebuilt successfully.")
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")
            st.session_state.rag_ollama_status = test_rag_ollama_status()
            st.rerun()

    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True, help="Clear RAG conversation history"):
            st.session_state.rag_history = []
            st.rerun()

    st.write("---")

    # ---- Knowledge base stats ----
    faiss_path = RAG_DOCUMENTS_DIR.parent / "faiss_index"
    if faiss_path.exists():
        n_docs = len(list(RAG_DOCUMENTS_DIR.glob("*.md")))
        st.caption(f"📚 Knowledge base: **{n_docs}** source documents indexed")
    else:
        st.info("Knowledge base has not been built yet. Click **Rebuild Index** or ask a question to auto-build.")

    if not st.session_state.rag_history:
        with st.chat_message("assistant"):
            st.write("Hello! Ask any question about this project.")

    # ---- Display chat history ----
    for entry in st.session_state.rag_history:
        with st.chat_message("user"):
            st.write(entry["question"])
        with st.chat_message("assistant"):
            st.write(entry["answer"])
            if entry.get("sources"):
                with st.expander("📄 Source documents used", expanded=False):
                    for src in entry["sources"]:
                        st.markdown(f"- `{src}`")

    # ---- Chat input ----
    if user_question := st.chat_input("Ask about this project …"):
        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching project knowledge base …"):
                try:
                    result = query_rag(user_question)
                    answer = result["answer"]
                    sources = result.get("sources", [])
                    context_found = result.get("context_found", True)

                    st.write(answer)

                    if sources:
                        with st.expander("📄 Source documents used", expanded=False):
                            for src in sources:
                                st.markdown(f"- `{src}`")

                    if not context_found:
                        st.info("ℹ️ No highly relevant context was found in the knowledge base. The answer may be general.")

                    st.session_state.rag_history.append({
                        "question": user_question,
                        "answer": answer,
                        "sources": sources,
                        "context_found": context_found,
                    })
                except Exception as exc:
                    st.error(f"❌ RAG query failed: {exc}")
                    st.info("Tip: Ensure Ollama is running (`ollama serve`) and `llama3.2` is available (`ollama pull llama3.2`).")


# ---------------------------------------------------------------------------
# 🔍 GOOGLE LENS / REVERSE IMAGE SEARCH PAGE
# ---------------------------------------------------------------------------
def show_google_lens():
    st.title("🔎 Google Lens / Reverse Image Search")
    st.write("---")

    service = st.session_state.google_lens_service
    sample_images = service.get_sample_images()

    col_input, col_preview = st.columns([1.2, 1.0])

    with col_input:
        st.subheader("1. Select or Upload Image")
        input_choice = st.radio(
            "Input Method",
            ["Preset Sample Image", "Upload Custom Image"],
            horizontal=True,
            key="gl_input_method"
        )

        selected_image_path = None

        if input_choice == "Preset Sample Image":
            if sample_images:
                sample_options = {img.name: img for img in sample_images}
                chosen_name = st.selectbox(
                    "Choose a sample image:",
                    list(sample_options.keys()),
                    key="gl_sample_select"
                )
                selected_image_path = sample_options[chosen_name]
            else:
                st.info("No preset sample images found in `data/input_images/`.")
        else:
            uploaded_file = st.file_uploader(
                "Upload image (JPG, PNG, JPEG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key="gl_file_uploader"
            )
            if uploaded_file:
                temp_dir = Path(tempfile.gettempdir()) / "google_lens_uploads"
                temp_dir.mkdir(parents=True, exist_ok=True)
                temp_path = temp_dir / uploaded_file.name
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                selected_image_path = temp_path

        st.write("")
        search_btn = st.button(
            "🚀 Search with Google Lens (Open Chromium)",
            type="primary",
            use_container_width=True,
            disabled=selected_image_path is None or st.session_state.google_lens_in_progress
        )

    with col_preview:
        st.subheader("Image Preview")
        if selected_image_path and Path(selected_image_path).exists():
            st.image(
                str(selected_image_path),
                caption=f"Selected: {Path(selected_image_path).name}",
                use_container_width=True
            )
        else:
            st.info("Select or upload an image to see preview.")

    # Execute Search Pipeline (visible Chromium on UI)
    if search_btn and selected_image_path:
        st.session_state.google_lens_in_progress = True
        progress_bar = st.progress(0)
        status_box = st.empty()

        def on_progress(step: int, total: int, title: str, desc: str):
            pct = int((step / total) * 100)
            progress_bar.progress(pct)
            status_box.info(f"**{title}** — {desc}")

        with st.spinner("Opening Chromium browser and searching Google Lens..."):
            pipeline_res = service.run_pipeline(
                image_path=selected_image_path,
                headless=False,  # Visible Chromium window as requested
                progress_callback=on_progress
            )
            st.session_state.google_lens_result = pipeline_res
            st.session_state.google_lens_in_progress = False
            progress_bar.empty()
            status_box.empty()
            st.rerun()

    # Automatically load existing cached results if not yet loaded in session
    if st.session_state.google_lens_result is None:
        cached = service.load_cached_results()
        if cached:
            st.session_state.google_lens_result = cached

    # Display Results Section
    res = st.session_state.google_lens_result
    if res:
        st.write("---")
        if not res.success:
            st.error(f"❌ **Search Failed**: {res.error_message or 'Unknown error occurred.'}")
            return

        st.subheader("📊 Search Results & Profile Analysis")

        # Metrics Banner
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        total_raw = len(res.raw_results)
        total_social = len(res.verified_results or res.final_results or res.clean_social_results)
        usernames_found = 0
        if res.enriched_df is not None and "Extracted Username" in res.enriched_df.columns:
            usernames_found = int((res.enriched_df["Extracted Username"].astype(str).str.strip() != "").sum())

        with m_col1:
            st.metric("Total Web Results", f"{total_raw:,}")
        with m_col2:
            st.metric("Social Media Matches", f"{total_social:,}")
        with m_col3:
            st.metric("Extracted Usernames", f"{usernames_found:,}")
        with m_col4:
            st.metric("Detected Platforms", f"{len(res.platform_counts):,}")

        st.write("")

        # Simplified Results Tabs
        tab_verified, tab_platform, tab_raw = st.tabs([
            "🎯 Verified Social Matches",
            "📈 Platform Analytics",
            "🌐 All Web Results",
        ])

        with tab_verified:
            st.markdown("##### Verified Public Social Profiles & Content")
            if res.enriched_df is not None and not res.enriched_df.empty:
                display_df = res.enriched_df.copy()
                st.dataframe(
                    display_df,
                    use_container_width=True,
                    column_config={
                        "url": st.column_config.LinkColumn("Profile / Content URL"),
                        "URL": st.column_config.LinkColumn("Profile / Content URL"),
                    }
                )
            elif res.verified_results:
                df_v = pd.DataFrame(res.verified_results)
                st.dataframe(
                    df_v,
                    use_container_width=True,
                    column_config={"url": st.column_config.LinkColumn("URL")}
                )
            else:
                st.warning("No social media profiles detected for this image.")

        with tab_platform:
            st.markdown("##### Platform Distribution")
            if res.platform_counts:
                col_chart, col_p_table = st.columns([1.5, 1.0])
                with col_chart:
                    chart_df = pd.DataFrame({
                        "Platform": list(res.platform_counts.keys()),
                        "Count": list(res.platform_counts.values())
                    }).sort_values(by="Count", ascending=False)
                    st.bar_chart(chart_df.set_index("Platform"))
                with col_p_table:
                    st.table(chart_df.reset_index(drop=True))
            else:
                st.info("No platform distribution data available.")

        with tab_raw:
            st.markdown(f"##### All Extracted Web Results ({total_raw} Total)")
            if res.raw_results:
                df_raw = pd.DataFrame(res.raw_results)
                st.dataframe(
                    df_raw,
                    use_container_width=True,
                    column_config={"url": st.column_config.LinkColumn("Web Link")}
                )
            else:
                st.info("No raw links extracted from HTML.")


# ---------------------------------------------------------------------------
# Router Execution
# ---------------------------------------------------------------------------
if page == "📥 Reddit & EDA":
    show_reddit_eda()
elif page == "🤖 Machine Learning":
    show_machine_learning()
elif page == "🧠 ANN":
    show_ann()
elif page == "🔢 CNN":
    show_cnn()
elif page == "🚗 Vehicle Detection":
    show_vehicle_detection()
elif page == "📊 Chart Analysis":
    show_chart_analysis()
elif page == "💬 AI Chatbot":
    show_chatbot()
elif page == "🧠 RAG Chatbot":
    show_rag_chatbot()
elif page == "🔎 Google Lens / Reverse Image Search":
    show_google_lens()
