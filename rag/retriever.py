"""
Retriever module for Project Knowledge RAG.

Handles:
- Loading persistent FAISS vector index and chunk database.
- Transforming query text into dense normalized vector.
- Executing cosine similarity search with score thresholding.
- Fallback to NumPy matrix dot-product if needed.
"""

import sys
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import (
    FAISS_INDEX_FILE,
    CHUNKS_FILE,
    EMBEDDINGS_FILE,
    EMBEDDINGS_DIR,
    TOP_K,
    SIMILARITY_THRESHOLD,
)
from rag.ingestion import LocalDenseEmbedder, build_knowledge_base

logger = logging.getLogger(__name__)


class KnowledgeRetriever:
    def __init__(self):
        self.embedder = LocalDenseEmbedder()
        self.index = None
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self._load_resources()

    def _load_resources(self):
        """
        Loads embedder, FAISS index, chunk metadata, and embeddings array.
        Builds knowledge base automatically if missing.
        """
        embedder_path = EMBEDDINGS_DIR / "embedder.pkl"
        
        if not (FAISS_INDEX_FILE.exists() and CHUNKS_FILE.exists() and embedder_path.exists()):
            logger.info("RAG artifacts not found. Initiating automated knowledge base build...")
            build_knowledge_base(force_rebuild=True)
            
        try:
            self.embedder.load(embedder_path)
            self.index = faiss.read_index(str(FAISS_INDEX_FILE))
            
            with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
                
            if EMBEDDINGS_FILE.exists():
                self.embeddings = np.load(str(EMBEDDINGS_FILE))
        except Exception as e:
            logger.error("Error loading RAG resources: %s. Rebuilding index...", e)
            build_knowledge_base(force_rebuild=True)
            self.embedder.load(embedder_path)
            self.index = faiss.read_index(str(FAISS_INDEX_FILE))
            with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)

    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD
    ) -> List[Dict[str, Any]]:
        """
        Searches the knowledge base for chunks most relevant to the query.
        
        Returns:
            List of dicts: [
                {
                    "id": int,
                    "source": str,
                    "header": str,
                    "text": str,
                    "score": float (cosine similarity between 0 and 1)
                }, ...
            ]
        """
        if not query or not query.strip():
            return []
            
        # Transform query into normalized vector
        query_vector = self.embedder.transform([query.strip()])
        
        results = []
        
        # Primary search via FAISS
        try:
            if self.index is not None:
                scores, indices = self.index.search(query_vector, min(top_k * 2, len(self.chunks)))
                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0 and idx < len(self.chunks):
                        score_val = float(score)
                        if score_val >= threshold:
                            chunk_data = dict(self.chunks[idx])
                            chunk_data["score"] = score_val
                            results.append(chunk_data)
        except Exception as faiss_err:
            logger.warning("FAISS search failed (%s); falling back to NumPy matrix search.", faiss_err)
            if self.embeddings is not None:
                # Cosine similarity is dot product on normalized vectors
                sims = np.dot(self.embeddings, query_vector.T).flatten()
                top_indices = np.argsort(sims)[::-1][:top_k * 2]
                for idx in top_indices:
                    score_val = float(sims[idx])
                    if score_val >= threshold and idx < len(self.chunks):
                        chunk_data = dict(self.chunks[idx])
                        chunk_data["score"] = score_val
                        results.append(chunk_data)

        # Truncate to top_k and sort descending by score
        results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]
        return results


# Global singleton instance for Streamlit reuse
_retriever_instance = None

def get_retriever() -> KnowledgeRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = KnowledgeRetriever()
    return _retriever_instance
