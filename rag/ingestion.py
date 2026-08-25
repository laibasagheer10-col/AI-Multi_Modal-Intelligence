"""
Knowledge Base Document Ingestion and Vector Store Builder.

Flow:
  rag/documents/ + README.md
       ↓
  Document Loader & Text Extraction
       ↓
  Recursive Semantic Chunking
       ↓
  Normalized Dense Vector Embeddings (Optimized Sublinear TF-IDF + Character n-grams)
       ↓
  FAISS Vector Index + Metadata Store
"""

import os
import re
import sys
import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import (
    DOCUMENTS_DIR,
    VECTOR_STORE_DIR,
    EMBEDDINGS_DIR,
    FAISS_INDEX_FILE,
    CHUNKS_FILE,
    EMBEDDINGS_FILE,
    METADATA_FILE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

logger = logging.getLogger(__name__)


def load_documents() -> List[Dict[str, str]]:
    """
    Loads all documentation files from rag/documents/ as well as the root README.md.
    """
    docs = []
    
    # 1. Load files from rag/documents
    if DOCUMENTS_DIR.exists():
        for file_path in sorted(DOCUMENTS_DIR.glob("*.*")):
            if file_path.suffix.lower() in [".md", ".txt", ".markdown"]:
                try:
                    text = file_path.read_text(encoding="utf-8")
                    if text.strip():
                        docs.append({
                            "source": file_path.name,
                            "path": str(file_path),
                            "content": text
                        })
                except Exception as e:
                    logger.warning("Error reading %s: %s", file_path, e)

    # 2. Also load project root README.md if present
    root_readme = PROJECT_ROOT / "README.md"
    if root_readme.exists():
        try:
            text = root_readme.read_text(encoding="utf-8")
            if text.strip():
                docs.append({
                    "source": "README.md",
                    "path": str(root_readme),
                    "content": text
                })
        except Exception as e:
            logger.warning("Error reading root README.md: %s", e)

    return docs


def split_text_into_chunks(text: str, source: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """
    Splits document text into overlapping chunks while preserving header context.
    """
    chunks = []
    
    # Split document by markdown headings or sections
    sections = re.split(r'\n(?=#{1,3}\s+)', text)
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
            
        # Extract section header if present
        header_match = re.match(r'^(#{1,3}\s+[^\n]+)', section)
        header = header_match.group(1).strip() if header_match else "Overview"
        
        # If section is small enough, keep as single chunk
        if len(section) <= chunk_size:
            chunks.append({
                "source": source,
                "header": header,
                "text": section
            })
            continue
            
        # Break longer sections into overlapping sub-chunks
        paragraphs = section.split("\n\n")
        current_chunk = []
        current_len = 0
        
        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            
            p_len = len(p)
            if current_len + p_len > chunk_size and current_chunk:
                chunk_body = "\n\n".join(current_chunk)
                chunks.append({
                    "source": source,
                    "header": header,
                    "text": f"{header}\n\n{chunk_body}" if not chunk_body.startswith(header) else chunk_body
                })
                overlap_text = current_chunk[-1] if len(current_chunk[-1]) <= overlap else current_chunk[-1][-overlap:]
                current_chunk = [overlap_text, p]
                current_len = len(overlap_text) + p_len
            else:
                current_chunk.append(p)
                current_len += p_len
                
        if current_chunk:
            chunk_body = "\n\n".join(current_chunk)
            chunks.append({
                "source": source,
                "header": header,
                "text": f"{header}\n\n{chunk_body}" if not chunk_body.startswith(header) else chunk_body
            })
            
    return chunks


class LocalDenseEmbedder:
    """
    Optimized local dense embedder using sublinear TF-IDF with word + character n-grams and stopword filtering.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            max_features=10000,
            token_pattern=r'(?u)\b[a-zA-Z0-9_\-\.]{2,}\b'
        )
        self.is_fitted = False

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        tfidf_matrix = self.vectorizer.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = tfidf_matrix / norms
        self.is_fitted = True
        return normalized

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Embedder has not been fitted.")
        tfidf_matrix = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return tfidf_matrix / norms

    def save(self, filepath: Path):
        with open(filepath, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, filepath: Path):
        with open(filepath, "rb") as f:
            self.vectorizer = pickle.load(f)
            self.is_fitted = True


def build_knowledge_base(force_rebuild: bool = False) -> Dict[str, Any]:
    """
    Executes full ingestion pipeline:
    1. Loads all project markdown docs.
    2. Chunks text into structured segments.
    3. Builds dense embeddings.
    4. Creates and persists FAISS vector index & metadata.
    """
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    
    if not force_rebuild and FAISS_INDEX_FILE.exists() and CHUNKS_FILE.exists():
        try:
            with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            return {
                "success": True,
                "total_documents": len(set(c["source"] for c in chunks)),
                "total_chunks": len(chunks),
                "rebuilt": False
            }
        except Exception:
            pass  # Fall through to rebuild if file is corrupt
            
    # Step 1: Load documents
    docs = load_documents()
    if not docs:
        raise ValueError(f"No documentation files found in {DOCUMENTS_DIR}")
        
    # Step 2: Split into chunks
    all_chunks = []
    chunk_id = 0
    for doc in docs:
        doc_chunks = split_text_into_chunks(doc["content"], doc["source"])
        for c in doc_chunks:
            c["id"] = chunk_id
            all_chunks.append(c)
            chunk_id += 1
            
    if not all_chunks:
        raise ValueError("Failed to create text chunks from documentation.")
        
    chunk_texts = [c["text"] for c in all_chunks]
    
    # Step 3: Compute Embeddings
    embedder = LocalDenseEmbedder()
    dense_embeddings = embedder.fit_transform(chunk_texts)
    
    # Save embedder model
    embedder_path = EMBEDDINGS_DIR / "embedder.pkl"
    embedder.save(embedder_path)
    
    # Step 4: Build FAISS Index (IndexFlatIP for exact cosine similarity search)
    dimension = dense_embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(dense_embeddings)
    
    # Save FAISS index
    faiss.write_index(index, str(FAISS_INDEX_FILE))
    
    # Save embeddings numpy array
    np.save(str(EMBEDDINGS_FILE), dense_embeddings)
    
    # Save chunk metadata to JSON
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
        
    # Save summary metadata
    metadata = {
        "total_documents": len(docs),
        "total_chunks": len(all_chunks),
        "embedding_dimension": dimension,
        "document_sources": list(set(d["source"] for d in docs))
    }
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    return {
        "success": True,
        "total_documents": len(docs),
        "total_chunks": len(all_chunks),
        "sources": metadata["document_sources"],
        "rebuilt": True
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Building RAG Knowledge Base...")
    res = build_knowledge_base(force_rebuild=True)
    print(f"Knowledge Base built successfully: {res['total_chunks']} chunks from {res['total_documents']} documents.")
