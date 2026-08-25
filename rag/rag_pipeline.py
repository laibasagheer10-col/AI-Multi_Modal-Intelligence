"""
RAG Pipeline for Grounded Project Documentation Question Answering.

Architecture:
  User Question
       ↓
  Local Retriever (FAISS Index + Local Embeddings)
       ↓
  Relevant Context Chunks (with Source Attribution)
       ↓
  Grounded Anti-Hallucination Prompt
       ↓
  Ollama LLM (llama3.2)
       ↓
  Answer + Cited Sources
"""

import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import requests

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.config import (
    OLLAMA_URL,
    OLLAMA_HEALTH_URL,
    MODEL_NAME,
    REQUEST_TIMEOUT,
    TOP_K,
    SIMILARITY_THRESHOLD,
)
from rag.retriever import get_retriever, KnowledgeRetriever

logger = logging.getLogger(__name__)

# Fallback message for missing or out-of-domain knowledge
NOT_FOUND_MESSAGE = "I couldn't find this information in the project knowledge base."


def test_ollama_status() -> Dict[str, Any]:
    """
    Checks if the local Ollama instance is active and has the required model.
    """
    status = {"connected": False, "model_available": False, "error": None}
    try:
        resp = requests.get(OLLAMA_HEALTH_URL, timeout=4)
        resp.raise_for_status()
        status["connected"] = True
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        base_name = MODEL_NAME.split(":")[0]
        status["model_available"] = any(
            name == MODEL_NAME or name.startswith(base_name) for name in models
        )
        if not status["model_available"]:
            status["error"] = f"Model '{MODEL_NAME}' not found in Ollama. Run: `ollama pull {MODEL_NAME}`"
    except requests.exceptions.ConnectionError:
        status["error"] = "Unable to connect to Ollama. Run: `ollama serve`"
    except requests.exceptions.Timeout:
        status["error"] = "Ollama connection timed out."
    except Exception as e:
        status["error"] = f"Ollama error: {str(e)}"
    return status


def build_rag_prompt(question: str, context_chunks: List[Dict[str, Any]]) -> str:
    """
    Constructs a grounded, anti-hallucination prompt combining retrieved context and question.
    """
    context_blocks = []
    for i, c in enumerate(context_chunks, 1):
        source = c.get("source", "Document")
        header = c.get("header", "")
        text = c.get("text", "").strip()
        context_blocks.append(f"--- [Context Chunk {i} | Source: {source} | {header}] ---\n{text}")
        
    joined_context = "\n\n".join(context_blocks)
    
    prompt = f"""You are the official Project Documentation Assistant for the AI Multi-Modal Platform.
Your duty is to answer questions about this project based strictly and exclusively on the provided project documentation context below.

CRITICAL GUIDELINES:
1. Use ONLY the facts and figures present in the PROJECT DOCUMENTATION CONTEXT.
2. If the user's question cannot be answered from the provided context, or if the context does not contain enough information, reply EXACTLY with:
   "{NOT_FOUND_MESSAGE}"
3. Do NOT make up, assume, or extrapolate facts, model accuracies, metrics, or dataset details not present in the context.
4. Keep your answer clear, factual, and concise.

--- PROJECT DOCUMENTATION CONTEXT ---
{joined_context}
------------------------------------

User Question: {question}

Assistant:"""
    return prompt


def query_rag(
    question: str,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
    retriever: Optional[KnowledgeRetriever] = None
) -> Dict[str, Any]:
    """
    Executes end-to-end RAG pipeline for a given question.
    
    Returns dict:
        {
            "question": str,
            "answer": str,
            "sources": List[str],
            "chunks": List[Dict[str, Any]],
            "context_found": bool,
            "error": Optional[str]
        }
    """
    result = {
        "question": question,
        "answer": "",
        "sources": [],
        "chunks": [],
        "context_found": False,
        "error": None
    }
    
    if not question or not question.strip():
        result["answer"] = "Please enter a question about the project."
        return result

    # 1. Retrieve relevant chunks
    r = retriever or get_retriever()
    try:
        chunks = r.retrieve(question, top_k=top_k, threshold=threshold)
    except Exception as e:
        logger.error("Error during retrieval: %s", e)
        result["error"] = f"Retrieval error: {str(e)}"
        result["answer"] = NOT_FOUND_MESSAGE
        return result

    if not chunks:
        result["answer"] = NOT_FOUND_MESSAGE
        return result

    result["chunks"] = chunks
    result["context_found"] = True
    
    # Extract unique source names
    sources = []
    for c in chunks:
        src = c.get("source")
        if src and src not in sources:
            sources.append(src)
    result["sources"] = sources

    # 2. Build Grounded Prompt
    prompt = build_rag_prompt(question.strip(), chunks)

    # 3. Call Ollama LLM
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
            },
            timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        data = response.json()
        raw_answer = data.get("response", "").strip()
        
        if not raw_answer:
            result["answer"] = NOT_FOUND_MESSAGE
        else:
            result["answer"] = raw_answer

    except requests.exceptions.ConnectionError:
        result["error"] = "Ollama connection error. Ensure `ollama serve` is running."
        # Provide clean extraction summary even if LLM is offline
        top_chunk_texts = [f"• **{c.get('source')}**: {c.get('text')[:200]}..." for c in chunks[:2]]
        result["answer"] = (
            f"⚠️ **Ollama is offline**, but relevant documentation was found:\n\n" +
            "\n\n".join(top_chunk_texts)
        )
    except requests.exceptions.Timeout:
        result["error"] = "Ollama request timed out."
        result["answer"] = "The AI model took too long to respond. Please try again."
    except Exception as e:
        logger.error("Error generating answer from Ollama: %s", e)
        result["error"] = str(e)
        result["answer"] = f"An error occurred while generating the answer: {str(e)}"

    return result
