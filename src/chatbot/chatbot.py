"""
Core chatbot logic for the AI Chatbot module.

Architecture (no RAG):
  User Message
       ↓
  build_prompt()  ←  System Prompt + Company Context + Conversation History
       ↓
  Ollama (localhost:11434)  →  llama3.2:latest
       ↓
  AI Response

This module is intentionally self-contained and does NOT import from any
other platform module (Reddit, EDA, ML, ANN, Computer Vision, Chart Analysis).

RAG upgrade path: Replace or augment COMPANY_CONTEXT in config.py with
a retrieved context string from a vector store. The rest of this file
does not need to change.
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any

import requests

from src.chatbot.config import (
    OLLAMA_URL,
    OLLAMA_HEALTH_URL,
    MODEL_NAME,
    REQUEST_TIMEOUT,
    MAX_HISTORY_TURNS,
    COMPANY_CONTEXT,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed exception hierarchy
# ---------------------------------------------------------------------------

class ChatbotError(Exception):
    """Base class for all chatbot errors."""


class OllamaConnectionError(ChatbotError):
    """Raised when Ollama cannot be reached at all."""


class OllamaTimeoutError(ChatbotError):
    """Raised when Ollama takes too long to respond."""


class OllamaModelError(ChatbotError):
    """Raised when the configured model is unavailable or returns an invalid response."""


class EmptyMessageError(ChatbotError):
    """Raised when the user submits a blank message."""


# ---------------------------------------------------------------------------
# Connection health check
# ---------------------------------------------------------------------------

def test_ollama_connection() -> Dict[str, Any]:
    """
    Pings the Ollama health endpoint to verify the server is reachable
    and the configured model is listed.

    Returns a dict with keys:
        connected  (bool)
        model_available  (bool)
        error  (str | None)
    """
    result: Dict[str, Any] = {
        "connected": False,
        "model_available": False,
        "error": None,
    }
    try:
        resp = requests.get(OLLAMA_HEALTH_URL, timeout=5)
        resp.raise_for_status()
        result["connected"] = True

        data = resp.json()
        models = data.get("models", [])
        model_names = [m.get("name", "") for m in models]
        # Accept both "llama3.2:latest" and "llama3.2"
        base = MODEL_NAME.split(":")[0]
        result["model_available"] = any(
            name == MODEL_NAME or name.startswith(base) for name in model_names
        )
        if not result["model_available"]:
            result["error"] = (
                f"Model '{MODEL_NAME}' not found in Ollama. "
                f"Run: ollama pull {MODEL_NAME}"
            )
    except requests.exceptions.ConnectionError:
        result["error"] = (
            "Unable to connect to Ollama. "
            "Make sure Ollama is running: ollama serve"
        )
    except requests.exceptions.Timeout:
        result["error"] = "Ollama health check timed out."
    except Exception as exc:
        result["error"] = f"Health check error: {exc}"

    return result


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompt(user_message: str, conversation_history: List[Dict[str, str]]) -> str:
    """
    Assembles the full prompt sent to Ollama.

    Format:
        [SYSTEM PROMPT + COMPANY CONTEXT]
        Conversation history (last MAX_HISTORY_TURNS turns)
        Current user message

    Args:
        user_message: The latest message from the user.
        conversation_history: List of dicts with keys "role" ("user"|"assistant")
                              and "content". Ordered oldest-first.

    Returns:
        A single string to pass as the Ollama prompt.
    """
    system_prompt = f"""You are a helpful, professional AI assistant for the AI-Powered Multi-Modal Intelligence and Analysis Platform.

Your role is to:
- Answer questions about the platform, its capabilities, and its technology stack.
- Help users understand how to use the various modules (Reddit Analysis, EDA, Classical ML, ANN, CNN, Vehicle Detection, Chart Analysis, and AI Chatbot).
- Answer general knowledge and conversational questions naturally and accurately.
- Be concise but informative.
- Maintain a professional and friendly tone.

Important guidelines:
- Use ONLY the platform information provided below to answer platform-specific questions.
- Do NOT invent or guess platform facts that are not listed in the information block.
- If asked about something not covered in the platform information, say clearly:
  "I don't have specific information about that. You may want to check the project documentation."
- If asked for company-specific data (sales, clients, contracts, employees, etc.) that is not in the information block, say:
  "That information is not available to me at this time."
- For general knowledge questions (programming, science, etc.), answer naturally and accurately.
- Do not mention that you are an Ollama model or llama3.2 unless directly asked.

{COMPANY_CONTEXT}
"""

    # Trim history to the last MAX_HISTORY_TURNS turns
    recent_history = conversation_history[-(MAX_HISTORY_TURNS * 2):]

    history_text = ""
    for turn in recent_history:
        role = turn.get("role", "user")
        content = turn.get("content", "").strip()
        if role == "user":
            history_text += f"\nUser: {content}"
        else:
            history_text += f"\nAssistant: {content}"

    full_prompt = f"{system_prompt}\n{history_text}\nUser: {user_message}\nAssistant:"
    return full_prompt


# ---------------------------------------------------------------------------
# Core chat function
# ---------------------------------------------------------------------------

def chat(
    user_message: str,
    conversation_history: List[Dict[str, str]] | None = None,
) -> str:
    """
    Sends a user message to Ollama and returns the assistant's response.

    Args:
        user_message: The latest message from the user.
        conversation_history: List of prior turns. Each item is a dict with
                              "role" and "content" keys.

    Returns:
        The assistant's response as a plain string.

    Raises:
        EmptyMessageError: If user_message is blank.
        OllamaConnectionError: If Ollama is not reachable.
        OllamaTimeoutError: If Ollama takes too long.
        OllamaModelError: If the model returns an invalid/missing response.
        ChatbotError: For other unexpected errors.
    """
    if not user_message or not user_message.strip():
        raise EmptyMessageError("Please enter a message.")

    if conversation_history is None:
        conversation_history = []

    prompt = build_prompt(user_message.strip(), conversation_history)

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        data = response.json()
        answer = data.get("response", "").strip()

        if not answer:
            raise OllamaModelError(
                "Ollama returned an empty response. "
                "The model may still be loading. Please try again."
            )

        return answer

    except requests.exceptions.ConnectionError as exc:
        logger.error("Ollama connection error: %s", exc)
        raise OllamaConnectionError(
            "Unable to connect to the AI model. "
            "Please make sure Ollama is running (ollama serve)."
        ) from exc

    except requests.exceptions.Timeout as exc:
        logger.error("Ollama timeout: %s", exc)
        raise OllamaTimeoutError(
            "The AI model took too long to respond. "
            "Please try again or shorten your message."
        ) from exc

    except requests.exceptions.HTTPError as exc:
        logger.error("Ollama HTTP error: %s", exc)
        raise OllamaModelError(
            f"The AI model returned an error (HTTP {exc.response.status_code}). "
            f"Make sure '{MODEL_NAME}' is installed: ollama pull {MODEL_NAME}"
        ) from exc

    except (KeyError, ValueError) as exc:
        logger.error("Ollama response parse error: %s", exc)
        raise OllamaModelError(
            "Received an unexpected response from the AI model. "
            "Please try again."
        ) from exc

    except Exception as exc:
        logger.error("Unexpected chatbot error: %s", exc)
        raise ChatbotError(
            "An unexpected error occurred while contacting the AI model."
        ) from exc
