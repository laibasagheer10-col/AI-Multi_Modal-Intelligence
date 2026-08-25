import pytest
from unittest.mock import patch, MagicMock
import requests

from src.chatbot.config import (
    OLLAMA_URL,
    OLLAMA_HEALTH_URL,
    MODEL_NAME,
    COMPANY_CONTEXT,
)
from src.chatbot.chatbot import (
    chat,
    build_prompt,
    test_ollama_connection as check_ollama_connection,
    EmptyMessageError,
    OllamaConnectionError,
    OllamaTimeoutError,
    OllamaModelError,
    ChatbotError,
)


def test_build_prompt_empty_history():
    prompt = build_prompt("What is this platform?", [])
    assert "User: What is this platform?" in prompt
    assert "Assistant:" in prompt
    assert "AI-Powered Multi-Modal Intelligence" in prompt


def test_build_prompt_with_multi_turn_history():
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    prompt = build_prompt("What services are available?", history)
    assert "User: Hello" in prompt
    assert "Assistant: Hi there!" in prompt
    assert "User: What services are available?" in prompt


def test_chat_empty_message():
    with pytest.raises(EmptyMessageError):
        chat("   ")


@patch("requests.post")
def test_chat_success(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"response": "The platform offers ML and Deep Learning modules."}
    mock_post.return_value = mock_resp

    answer = chat("Tell me about ML capabilities")
    assert "The platform offers ML" in answer
    mock_post.assert_called_once()


@patch("requests.post")
def test_chat_connection_error(mock_post):
    mock_post.side_effect = requests.exceptions.ConnectionError("Failed to connect")
    with pytest.raises(OllamaConnectionError):
        chat("Hello")


@patch("requests.post")
def test_chat_timeout(mock_post):
    mock_post.side_effect = requests.exceptions.Timeout("Request timed out")
    with pytest.raises(OllamaTimeoutError):
        chat("Hello")


@patch("requests.post")
def test_chat_http_error(mock_post):
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError("404 Not Found", response=mock_resp)
    mock_post.return_value = mock_resp

    with pytest.raises(OllamaModelError):
        chat("Hello")


@patch("requests.get")
def test_health_check_success(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"models": [{"name": "llama3.2:latest"}]}
    mock_get.return_value = mock_resp

    status = check_ollama_connection()
    assert status["connected"] is True
    assert status["model_available"] is True
    assert status["error"] is None


@patch("requests.get")
def test_health_check_ollama_offline(mock_get):
    mock_get.side_effect = requests.exceptions.ConnectionError("Connection refused")
    status = check_ollama_connection()
    assert status["connected"] is False
    assert status["model_available"] is False
    assert "Unable to connect" in status["error"]
