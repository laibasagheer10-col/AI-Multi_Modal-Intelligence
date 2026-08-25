"""
Unit and integration tests for the Project Knowledge RAG pipeline.
"""

import pytest
from pathlib import Path
from rag.config import DOCUMENTS_DIR, VECTOR_STORE_DIR, CHUNKS_FILE, FAISS_INDEX_FILE
from rag.ingestion import build_knowledge_base, load_documents, split_text_into_chunks
from rag.retriever import KnowledgeRetriever
from rag.rag_pipeline import query_rag, build_rag_prompt, NOT_FOUND_MESSAGE


def test_load_documents():
    docs = load_documents()
    assert len(docs) >= 5
    sources = [d["source"] for d in docs]
    assert "01_project_overview.md" in sources
    assert "03_ml_and_deep_learning.md" in sources


def test_split_text_into_chunks():
    sample_text = """# Header 1
This is a sample document for testing chunking. It contains multiple sentences.

## Subheader 2
Here is another section with more details. Testing paragraph splitting."""
    chunks = split_text_into_chunks(sample_text, "test_doc.md", chunk_size=100, overlap=20)
    assert len(chunks) >= 2
    for c in chunks:
        assert "text" in c
        assert "source" in c
        assert c["source"] == "test_doc.md"


def test_knowledge_base_built():
    res = build_knowledge_base(force_rebuild=True)
    assert res["success"] is True
    assert res["total_chunks"] > 0
    assert CHUNKS_FILE.exists()
    assert FAISS_INDEX_FILE.exists()


def test_retriever_relevant_queries():
    retriever = KnowledgeRetriever()
    
    # 1. Classical ML query
    ml_chunks = retriever.retrieve("What models are used in classical machine learning?", top_k=2)
    assert len(ml_chunks) > 0
    assert any("ml" in c["source"].lower() or "overview" in c["source"].lower() or "readme" in c["source"].lower() for c in ml_chunks)
    
    # 2. ANN dataset query
    ann_chunks = retriever.retrieve("What dataset is used for ANN?", top_k=2)
    assert len(ann_chunks) > 0
    assert any("breast" in c["text"].lower() for c in ann_chunks)
    
    # 3. Vehicle Detection query
    vehicle_chunks = retriever.retrieve("What vehicle classes does YOLO detect?", top_k=2)
    assert len(vehicle_chunks) > 0
    assert any("car" in c["text"].lower() and "truck" in c["text"].lower() for c in vehicle_chunks)


def test_retriever_out_of_domain_query():
    retriever = KnowledgeRetriever()
    chunks = retriever.retrieve("supercalifragilisticexpialidocious alien spaceship from galaxies unknown", top_k=2, threshold=0.08)
    assert len(chunks) == 0


def test_build_rag_prompt():
    chunks = [
        {"source": "test.md", "header": "Test Header", "text": "This is sample project context."}
    ]
    prompt = build_rag_prompt("What is this?", chunks)
    assert "PROJECT DOCUMENTATION CONTEXT" in prompt
    assert "This is sample project context." in prompt
    assert "What is this?" in prompt
