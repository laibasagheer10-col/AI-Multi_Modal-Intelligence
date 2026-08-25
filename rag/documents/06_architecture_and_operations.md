# System Architecture, Tech Stack & Operational Guide

## Technology Stack
- **Language**: Python 3.10+ (tested on Python 3.12).
- **Web UI & Dashboard**: Streamlit (`app.py`).
- **Deep Learning**: TensorFlow 2.21, tf-keras, Keras 3.
- **Computer Vision**: OpenCV (cv2), EasyOCR, Pillow (PIL), Matplotlib.
- **Machine Learning & EDA**: Scikit-Learn, Pandas, NumPy, Seaborn, SciPy.
- **Vector Search & RAG**: FAISS (faiss-cpu), scikit-learn embeddings / TF-IDF fallback, JSON metadata store.
- **Web Automation**: Microsoft Playwright (Chromium headless & headed modes), BeautifulSoup4.
- **Local Large Language Model**: Ollama (`llama3.2:latest`) running locally on `http://localhost:11434`.

## Starting the Application
1. Start Ollama (required for AI Chatbot and RAG Chatbot):
   ```powershell
   ollama serve
   ollama pull llama3.2:latest
   ```
2. Launch the Streamlit Dashboard:
   ```powershell
   python -m streamlit run app.py
   ```
3. Open `http://localhost:8501` in your browser.

## Rebuilding the RAG Knowledge Base
- In the Streamlit dashboard under the `🧠 RAG Chatbot` tab, click **"🔄 Rebuild Knowledge Base"**.
- Alternatively, run the ingestion script from the command line:
  ```powershell
  python rag/ingestion.py
  ```
