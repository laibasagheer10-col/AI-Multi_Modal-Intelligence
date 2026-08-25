# Phase 7 & 8: Google Lens Reverse Search, AI Chatbot & RAG

## Google Lens / Reverse Image Search Module
- **Technology**: Playwright with Chromium browser automation and BeautifulSoup HTML parser.
- **Implementation**: `src/google_lens/` (`pipeline.py`, `config.py`, `service.py`).
- **Core Workflow**:
  1. Uploads custom image or selects preset sample.
  2. Launches Chromium browser (visible mode) and submits the image to Google Lens reverse visual search.
  3. Scrapes resulting visual matches and links.
  4. Filters, cleans, and verifies public social media profiles across 7 platforms:
     - Instagram (`instagram.com/`)
     - TikTok (`tiktok.com/@`)
     - YouTube (`youtube.com/@`, `youtube.com/c/`, `youtube.com/user/`)
     - LinkedIn (`linkedin.com/in/`, `linkedin.com/company/`)
     - Pinterest (`pinterest.com/`)
     - Facebook (`facebook.com/`)
     - X / Twitter (`twitter.com/`, `x.com/`)
  5. Extracts public usernames, computes platform distribution analytics, and displays interactive dataframes and bar charts.

## Standalone AI Chatbot (`💬 AI Chatbot`)
- **Technology**: Local Ollama server with `llama3.2:latest` large language model.
- **Implementation**: `src/chatbot/` (`chatbot.py`, `config.py`).
- **Architecture**:
  - Independent direct conversational assistant.
  - Does **NOT** use RAG, vector stores, or document retrieval.
  - Does **NOT** depend on Chart Analysis or Reddit modules.
  - Supports open-ended technical questions, general programming queries, and system guidance.
  - Includes connection health checks, timeout handling, and multi-turn session chat history.

## Project Knowledge RAG Chatbot (`🧠 RAG Chatbot`)
- **Technology**: Local Document Ingestion, Embedding Generation, FAISS Vector Index, Semantic Retriever, and Ollama `llama3.2` grounded prompt inference.
- **Implementation**: `rag/` (`ingestion.py`, `retriever.py`, `rag_pipeline.py`, `config.py`, `documents/`).
- **Architecture**:
  1. **Document Loader**: Loads markdown, text, and PDF project documentation from `rag/documents/`.
  2. **Text Chunking**: Splits text into overlapping segments (chunk size: 500 chars, overlap: 100 chars) preserving source document metadata.
  3. **Embeddings**: Computes dense vector embeddings locally.
  4. **Vector Store**: Indexes vectors using FAISS (IndexFlatIP / IndexFlatL2 with normalization) with persistent disk storage (`faiss_index.bin`, `chunks.json`).
  5. **Semantic Retriever**: Queries the index with cosine similarity, applies relevance thresholds, and extracts Top-$K$ relevant chunks.
  6. **Grounded LLM Prompting**: Prompts Ollama `llama3.2` with strict project context.
  7. **Anti-Hallucination**: If context is missing or irrelevant, responds: `"I couldn't find this information in the project knowledge base."`
  8. **Source Attribution**: Always returns the exact filenames and sources utilized for the generated answer.
