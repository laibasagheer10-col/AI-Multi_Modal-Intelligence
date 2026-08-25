"""
Centralized configuration for the AI Chatbot module.

All Ollama and model settings live here so they can be changed in one place.
When RAG is added later, the retrieval configuration will be added to this file.
"""

# ---------------------------------------------------------------------------
# Ollama Connection
# ---------------------------------------------------------------------------
# Reusing the same Ollama setup as the existing chatbot backend and Chart Q&A.
OLLAMA_URL: str = "http://localhost:11434/api/generate"
OLLAMA_HEALTH_URL: str = "http://localhost:11434/api/tags"
MODEL_NAME: str = "llama3.2:latest"

# Seconds to wait for a response from the LLM
REQUEST_TIMEOUT: int = 120

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------
# Maximum number of prior conversation turns to include in the prompt.
# Each "turn" = 1 user message + 1 assistant message.
MAX_HISTORY_TURNS: int = 10

# ---------------------------------------------------------------------------
# Company / Platform Context
# ---------------------------------------------------------------------------
# This block is intentionally separated so it can be replaced by a RAG
# retriever later. Do NOT scatter platform facts throughout other files.
#
# Source: README.md + app.py overview page (read during implementation).
# If information is not listed here, the chatbot is instructed to say so.
# ---------------------------------------------------------------------------
COMPANY_CONTEXT: str = """
=== PLATFORM INFORMATION ===

Platform Name: AI-Powered Multi-Modal Intelligence and Analysis Platform

Description:
This is a unified capstone intelligence dashboard that combines advanced data
collection, exploratory data analysis, classical machine learning, deep
learning, computer vision, and conversational AI techniques into a single
coherent application.

Core Capabilities:
1. Reddit Lead Collection & EDA
   - Playwright-based Reddit scraper that collects posts by keyword
   - Cleans, deduplicates, and validates Reddit leads
   - Statistical EDA: distributions, missing values, outliers, correlations

2. Classical Machine Learning
   - Multiple scikit-learn classifiers and regressors evaluated automatically
   - Models: SVC (best classifier), Random Forest, Logistic Regression, KNN, Decision Tree
   - Datasets: scikit-learn Breast Cancer (classification), Diabetes (regression)
   - Cross-validation, hyperparameter tuning, and ensemble comparisons

3. Deep Learning — ANN (Artificial Neural Network)
   - Interactive custom ANN architecture builder
   - User-configurable hidden layers, neurons, activations (ReLU, Sigmoid)
   - Optimizers: Adam, SGD
   - Live training progress, loss/accuracy curves, evaluation metrics

4. Deep Learning — CNN (Convolutional Neural Network)
   - MNIST handwritten digit classification
   - Model A vs Model B accuracy/loss comparison
   - Data augmentation impact analysis

5. Computer Vision — Vehicle Detection
   - Real-time vehicle counting and classification using YOLOv3 and OpenCV
   - Supports: cars, motorbikes, buses, trucks
   - Works on uploaded images, video files, or webcam

6. Chart Analysis & Classification
   - MobileNetV2 chart layout classifier (95.5% accuracy on ChartGalaxy)
   - EasyOCR text extraction from chart images
   - Category-value data extraction and horizontal bar chart reconstruction

7. Chart Q&A (Conversational AI)
   - Answers questions about uploaded chart images
   - Grounded in OCR-extracted chart content
   - Powered by local Ollama LLM (llama3.2)

8. AI Chatbot (This module)
   - Standalone conversational assistant
   - Powered by local Ollama llama3.2 model
   - Maintains conversation history per session

Technology Stack:
- Language: Python 3.12
- Dashboard: Streamlit
- Machine Learning: scikit-learn, TensorFlow/Keras
- Computer Vision: OpenCV, YOLOv3, MobileNetV2, EasyOCR
- LLM: Ollama (llama3.2:latest) running locally at http://localhost:11434
- Data: pandas, numpy, matplotlib, seaborn
- Web scraping: Playwright (Chromium)

Model Performance:
- Best Classical ML Classifier: SVC (Support Vector Classifier)
- CNN Test Accuracy on MNIST: 99.0%
- Chart Classifier Accuracy: 95.5%

Notes:
- All AI inference runs locally (no cloud APIs required for core features)
- RAG (Retrieval-Augmented Generation) will be added in a future enhancement
- Company-specific documents are not yet indexed; answers are based on the
  platform information above only

=== END PLATFORM INFORMATION ===
"""
