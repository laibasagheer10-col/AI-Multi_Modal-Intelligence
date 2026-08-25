# AI-Powered Multi-Modal Intelligence and Analysis Platform

## Executive Overview
The AI-Powered Multi-Modal Intelligence Platform is a comprehensive, production-grade intelligence suite integrating data scraping, exploratory data analysis, classical machine learning, deep learning, computer vision, reverse visual search, standalone conversational AI, and grounded project-documentation RAG.

## Primary System Objectives
- Provide an all-in-one unified dashboard built with Streamlit (`app.py`).
- Execute end-to-end data workflows from web scraping to deep learning inference.
- Support real-time computer vision for vehicle detection and chart layout parsing.
- Offer two completely independent AI conversational systems:
  1. **AI Chatbot**: A standalone conversational assistant for open-ended queries.
  2. **RAG Chatbot**: A retrieval-augmented assistant grounded exclusively in project documentation.

## Core Modules & Sections
1. **🏠 Overview**: High-level platform metrics, lifecycle summary, and architectural flowchart.
2. **📥 Reddit & EDA**: Playwright-based lead scraping, data cleaning, and automated EDA report generation.
3. **🤖 Machine Learning**: Scikit-Learn classification and regression benchmarks, cross-validation, tuning, and ensembles.
4. **🧠 ANN**: Artificial Neural Network for tabular binary medical diagnostics (Breast Cancer dataset) with optimizer comparisons (`adam`, `sgd`, `rmsprop`).
5. **🔢 CNN**: Convolutional Neural Network for MNIST digit recognition with data augmentation and confusion matrix evaluation.
6. **🚗 Vehicle Detection**: Real-time YOLOv3 and OpenCV detection and counting for cars, motorbikes, buses, and trucks.
7. **📊 Chart Analysis**: MobileNetV2 layout classification, EasyOCR text extraction, statistical analysis, and plot reconstruction (strictly without chatbot/RAG).
8. **💬 AI Chatbot**: Standalone conversational assistant powered by local Ollama (`llama3.2`).
9. **🧠 RAG Chatbot**: Project knowledge assistant grounded in repository documentation using FAISS vector search.
10. **🔎 Google Lens / Reverse Image Search**: Automated visual search and social profile discovery using Playwright and Chromium.
