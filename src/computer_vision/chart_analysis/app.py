import sys
import tempfile
import pandas as pd
from pathlib import Path
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.computer_vision.chart_analysis.service import ChartAnalysisService, DISPLAY_NAMES
from src.computer_vision.chart_analysis.predictor import SELECTED_CLASSES


@st.cache_resource
def get_service():
    return ChartAnalysisService()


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


def main():
    st.set_page_config(page_title="Chart Intelligence", layout="wide", initial_sidebar_state="expanded")

    # --------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------
    st.sidebar.title("✦ Chart Intelligence")
    st.sidebar.markdown("*AI-powered chart classification and analysis*")
    st.sidebar.write("---")
    
    st.sidebar.subheader("System Settings")
    threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        help="Cutoff value below which a prediction is marked as 'uncertain'."
    )
    
    st.sidebar.write("---")
    st.sidebar.subheader("Supported Chart Types")
    for cls in SELECTED_CLASSES:
        st.sidebar.markdown(f"- {DISPLAY_NAMES.get(cls, cls)}")
    
    st.sidebar.write("---")
    st.sidebar.subheader("Explanation")
    st.sidebar.caption(
        "This system uses a trained MobileNetV2 deep learning classifier to identify the category "
        "of chart uploaded, runs EasyOCR to extract textual elements, and reconstructs structured statistical data."
    )
    
    # --------------------------------------------------
    # MAIN AREA
    # --------------------------------------------------
    st.title("📊 Chart Classification & Analysis")
    st.write("Upload a chart image to classify its layout structure and extract structured OCR and statistical data.")
    
    # Model Information Expandable Section
    with st.expander("ℹ️ Model Information & Specifications", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Backbone Network**: MobileNetV2")
            st.markdown("**Pretraining Source**: ImageNet weights")
            st.markdown("**Input Size**: 224 × 224 × 3")
            st.markdown("**Trained Classes**: 5 distinct chart variations")
        with col2:
            st.markdown("**Experimental Test Accuracy**: `95.45%` (21/22 correct)")
            st.markdown("**Training Dataset Size**: 107 preview-derived images")
            st.markdown("**Data Source**: ChartGalaxy (HuggingFace Preview Split)")
        st.info(
            "Note: This is an initial proof-of-concept model trained on a small preview-derived dataset. "
            "It supports only the five selected categories and is not ready for arbitrary charts outside this distribution."
        )
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload Chart (PNG, JPG, JPEG, WEBP)",
        type=["png", "jpg", "jpeg", "webp"]
    )
    
    if uploaded_file is not None:
        if "current_image_name" not in st.session_state or st.session_state.current_image_name != uploaded_file.name:
            st.session_state.current_image_name = uploaded_file.name
            st.session_state.prediction = None
            st.session_state.extraction = None
            
        try:
            pil_image = Image.open(uploaded_file).convert("RGB")
        except Exception as e:
            st.error(f"Failed to open uploaded image: {e}")
            return
            
        main_col1, main_col2 = st.columns([1, 1.2])
        
        with main_col1:
            st.subheader("1. Uploaded Chart")
            st.image(pil_image, use_container_width=True)
            
        with main_col2:
            st.subheader("2. Chart Classification")
            
            service = get_service()
            if st.session_state.prediction is None:
                with st.spinner("Classifying and extracting text from chart..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_filepath = Path(tmp_file.name)
                    try:
                        res = service.analyze_chart(tmp_filepath, confidence_threshold=threshold)
                        st.session_state.prediction = res["prediction"]
                        st.session_state.extraction = res["extraction"]
                    finally:
                        if tmp_filepath.exists():
                            tmp_filepath.unlink()
                            
            prediction = st.session_state.prediction
            extraction = st.session_state.extraction
            
            if prediction:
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
                st.subheader("3. Extracted OCR Metadata")
                st.markdown(f"**Title**: `{extraction.get('title') or 'Not detected'}`")
                st.markdown(f"**X Axis**: `{extraction.get('x_axis_label') or 'Not detected'}`")
                st.markdown(f"**Y Axis**: `{extraction.get('y_axis_label') or 'Not detected'}`")
                
                if extraction.get("legend"):
                    st.markdown(f"**Legends/Series**: `{', '.join(extraction['legend'])}`")
     
        # Structured values panel
        st.write("---")
        if extraction:
            categories = extraction.get("categories", [])
            values = extraction.get("values")
            stats = extraction.get("statistics")
            
            st.subheader("4. Extracted Data & Reconstruction")

            warnings = extraction.get("warnings", [])
            for w in warnings:
                st.warning(f"⚠️ {w}")

            if values:
                col_df, col_plot = st.columns(2)
                with col_df:
                    val_df = pd.DataFrame({
                        "Category": categories,
                        "Value": values
                    })
                    st.dataframe(val_df, use_container_width=True)
                    
                    # Render statistics cards
                    if stats:
                        st.write("---")
                        st.markdown("**Core Statistics**")
                        stat_col1, stat_col2 = st.columns(2)
                        with stat_col1:
                            st.metric("Maximum", f"{stats['maximum']['value']}", f"Category: {stats['maximum']['category']}")
                            st.metric("Minimum", f"{stats['minimum']['value']}", f"Category: {stats['minimum']['category']}", delta_color="inverse")
                        with stat_col2:
                            st.metric("Mean Average", f"{stats['mean']:.2f}")
                            st.metric("Total Sum", f"{stats['total']}")
                
                with col_plot:
                    st.markdown("**Plot Reconstruction**")
                    plot_reconstructed_chart(categories, values, extraction.get("title"))
            else:
                st.info("Numerical values could not be reliably extracted from this chart.")
    else:
        st.info("Please upload an image to begin chart analysis.")


if __name__ == "__main__":
    main()
