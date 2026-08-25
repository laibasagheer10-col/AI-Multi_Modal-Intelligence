import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image

try:
    import pandas as pd
except Exception:
    pd = None

# Import custom modules
from preprocessing import ImagePreprocessor
from detector import GraphDetector
from ocr_engine import OCREngine
from rule_engine import RuleEngine
from value_extractor import ValueExtractor
from summary import SummaryGenerator
import utils

st.set_page_config(page_title="Graph Recognition & Analysis", layout="wide", page_icon="📊")

st.markdown("""
<style>
    .banner {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .banner h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
    }
    .banner p {
        margin-top: 0.5rem;
        margin-bottom: 0;
        opacity: 0.9;
        font-weight: 300;
    }
    
    /* Metric Card styling */
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
        border-color: #cbd5e1;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-size: 1.6rem;
        color: #1e293b;
        font-weight: 700;
    }
    
    /* Segment divider */
    .divider {
        height: 1px;
        background-color: #e2e8f0;
        margin: 2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Ensure output structures exist
utils.create_directory_structure()

# Sidebar Setup
st.sidebar.markdown("## 📊 GraphAI Settings")
st.sidebar.markdown("Fine-tune model confidence and system options below:")

conf_threshold = st.sidebar.slider(
    "YOLO Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
    help="Minimum confidence score to filter out detected components."
)

use_gpu = st.sidebar.checkbox("Enable GPU for OCR", value=False, help="Requires matching PyTorch CUDA setup.")

# Initialize Pipelines (Caching to prevent reload lag)
@st.cache_resource
def load_pipelines(_use_gpu):
    # Initialize engines
    preprocessor = ImagePreprocessor()
    detector = GraphDetector(model_path='models/best.pt')
    ocr_engine = OCREngine(gpu=_use_gpu)
    rule_engine = RuleEngine()
    value_extractor = ValueExtractor()
    summary_generator = SummaryGenerator()
    return preprocessor, detector, ocr_engine, rule_engine, value_extractor, summary_generator

preprocessor, detector, ocr_engine, rule_engine, value_extractor, summary_generator = load_pipelines(use_gpu)

# Banner header
st.markdown("""
<div class="banner">
    <h1>Graph Recognition & Analysis Tool</h1>
    <p>Upload any graph image to recognize its type, extract data components, and generate structured summaries using AI.</p>
</div>
""", unsafe_allow_html=True)

# File Uploader
uploaded_file = st.file_uploader(
    "Choose a graph image...", 
    type=["png", "jpg", "jpeg"],
    help="Upload a graph PNG, JPG, or JPEG file."
)

if uploaded_file is not None:
    # Read the uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Run Preprocessing Pipeline
    preproc_results = preprocessor.run_full_pipeline(image)
    resized_img = preproc_results['resized']
    
    # Make Columns for original preview and initial stats
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📥 Original Graph Upload")
        st.image(cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB), width="stretch")
        
    with col2:
        st.markdown("### 🧠 AI Analysis Running...")
        
        # 1. Run Component Detection (OpenCV heuristics or optional YOLO)
        detections = detector.detect(resized_img, confidence_threshold=conf_threshold)
        
        # 2. Run OCR text extraction (uses YOLO boxes if available, otherwise OpenCV cropping)
        ocr_results = ocr_engine.extract_graph_text(resized_img, detections, use_yolo=detector.use_yolo)
        
        # 3. Run Rule Engine for Classification
        classification = rule_engine.classify_graph_type(
            preprocessed_data=preproc_results,
            ocr_results=ocr_results,
            detections=detections,
            use_yolo=detector.use_yolo
        )
        graph_type = classification['graph_type']
        
        # 4. Extract numerical/categorical values
        val_extraction = value_extractor.extract_values(graph_type, detections, ocr_results, resized_img)
        data_points = val_extraction['data_points']
        
        # 5. Generate summary report
        report = summary_generator.generate_report(graph_type, ocr_results, val_extraction)
        
        # Show key high level metrics in columns
        trend = report.get('trend', 'N/A')
        st.markdown(f"**Identified Type:** {graph_type} (Confidence: {classification['confidence']:.2f})")
        
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Detected Graph Type</div>
                <div class="metric-value">{graph_type}</div>
            </div>
            """, unsafe_allow_html=True)
        with m_col2:
            display_trend = trend if graph_type != 'Pie Chart' else 'N/A'
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Identified Trend</div>
                <div class="metric-value">{display_trend}</div>
            </div>
            """, unsafe_allow_html=True)
    
    # Tabs for detailed inspection
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs([
        "📊 Extracted Values", 
        "🔍 Detected Components", 
        "⚙️ Preprocessing steps"
    ])
    
    with tab1:
        st.markdown("### 🗃️ Estimated Values Table")
        df = utils.convert_to_dataframe(data_points)
        
        if df:
            if isinstance(df, list):
                rows = df
                markdown_rows = ["| Index | Label | Value |", "| :--- | :--- | :--- |"]
                for row in rows:
                    markdown_rows.append(f"| {row.get('Index', '')} | {row.get('Label', '')} | {row.get('Value', '')} |")
                st.markdown("\n".join(markdown_rows))
            else:
                st.markdown("| Index | Label | Value |\n| :--- | :--- | :--- |")
                for _, row in df.iterrows():
                    st.markdown(f"| {row['Index']} | {row['Label']} | {row['Value']} |")
            
            # Download options
            csv_data = utils.dataframe_to_csv(df).encode('utf-8')
            st.download_button(
                label="📥 Download Data as CSV",
                data=csv_data,
                file_name=f"extracted_{uploaded_file.name.split('.')[0]}.csv",
                mime='text/csv'
            )
        else:
            st.warning("No data points were extracted. Check detection settings or manually annotate below.")
            
    with tab2:
        st.markdown("### 🔍 Component Detection & Bounding Boxes")
        st.markdown("The boxes below correspond to graph title, legend, plot area, bars, and markers detected:")
        
        # Draw detections
        det_img = utils.draw_detections(resized_img, detections)
        # Overlay extracted point alignment
        align_img = utils.draw_extracted_data(det_img, data_points, graph_type)
        
        st.image(cv2.cvtColor(align_img, cv2.COLOR_BGR2RGB), width="stretch")
        
        # Display detection logs
        with st.expander("Show raw detection logs"):
            st.json(detections)

    with tab3:
        st.markdown("### ⚙️ Image Preprocessing pipeline steps")
        st.markdown("Review the intermediate step outputs generated to enhance text and contour extraction:")
        
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("#### Binary Thresholded Image")
            st.image(preproc_results.get('thresholded', np.zeros_like(resized_img)), width="stretch", clamp=True)
        with p_col2:
            st.markdown("#### Canny Edges Image")
            st.image(preproc_results.get('edges', np.zeros_like(resized_img)), width="stretch", clamp=True)
else:
    st.info("👋 Upload a graph image from the file selector above to start graph analysis!")