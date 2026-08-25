"""
Configuration settings for the Project Knowledge RAG module.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAG_DIR = PROJECT_ROOT / "rag"
DOCUMENTS_DIR = RAG_DIR / "documents"
VECTOR_STORE_DIR = RAG_DIR / "vector_store"
EMBEDDINGS_DIR = RAG_DIR / "embeddings"

# Vector Store Artifacts
FAISS_INDEX_FILE = VECTOR_STORE_DIR / "faiss_index.bin"
CHUNKS_FILE = VECTOR_STORE_DIR / "chunks.json"
EMBEDDINGS_FILE = VECTOR_STORE_DIR / "embeddings.npy"
METADATA_FILE = VECTOR_STORE_DIR / "metadata.json"

# Chunking Configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Retrieval Configuration
TOP_K = 4
SIMILARITY_THRESHOLD = 0.05  # Cosine similarity cutoff for relevance

# Ollama LLM Configuration (reusing the centralized Ollama endpoint)
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_HEALTH_URL = "http://localhost:11434/api/tags"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
MODEL_NAME = "llama3.2:latest"
REQUEST_TIMEOUT = 120

# Ensure directories exist
for d in [DOCUMENTS_DIR, VECTOR_STORE_DIR, EMBEDDINGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
