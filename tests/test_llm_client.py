"""Tests for LLM client request construction and error handling."""
import json
from dataclasses import dataclass

import pytest
import requests

from src.llm.llm_client import LLMClient, LLMClientConfig, LLMMessage


@dataclass
class FakeResponse:
    """Minimal response object matching the subset of requests.Response we use."""

    status_code: int
    payload: dict

    def json(self):
        """Return the configured JSON payload."""
        return self.payload

    @property
    def text(self):
        """Return a readable response body for error messages."""
        return json.dumps(self.payload, ensure_ascii=False)


def test_llm_client_posts_openai_compatible_chat_completion(monkeypatch):
    """The client should call /chat/completions and parse assistant content."""
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResponse(200, {"choices": [{"message": {"content": "结构化回答"}}]})

    monkeypatch.setattr("requests.post", fake_post)
    client = LLMClient(
        LLMClientConfig(
            provider="openai-compatible",
            base_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key",
            temperature=0.2,
            max_tokens=256,
            timeout_seconds=30,
        )
    )

    response = client.chat([LLMMessage(role="user", content="问题")])

    assert response.content == "结构化回答"
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["json"]["model"] == "test-model"
    assert captured["json"]["messages"] == [{"role": "user", "content": "问题"}]


def test_llm_client_posts_gpt_responses_request(monkeypatch):
    """The gpt_responses provider should use /responses and parse output_text."""
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured.update({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResponse(200, {"output_text": "responses回答"})

    monkeypatch.setattr("requests.post", fake_post)
    client = LLMClient(
        LLMClientConfig(
            provider="gpt_responses",
            base_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key",
            temperature=0.2,
            max_tokens=256,
            timeout_seconds=30,
        )
    )

    response = client.chat([LLMMessage(role="system", content="系统"), LLMMessage(role="user", content="问题")])

    assert response.content == "responses回答"
    assert captured["url"] == "http://localhost:8000/v1/responses"
    assert captured["json"]["model"] == "test-model"
    assert "系统" in captured["json"]["input"]
    assert "问题" in captured["json"]["input"]
    assert captured["json"]["max_output_tokens"] == 256


def test_llm_client_raises_clear_error_for_bad_status(monkeypatch):
    """HTTP failures should not be silently swallowed."""

    def fake_post(url, headers, json, timeout):
        return FakeResponse(500, {"error": "server down"})

    monkeypatch.setattr("requests.post", fake_post)
    client = LLMClient(
        LLMClientConfig(
            provider="openai-compatible",
            base_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key",
        )
    )

    with pytest.raises(RuntimeError, match="LLM request failed"):
        client.chat([LLMMessage(role="user", content="问题")])


def test_llm_client_wraps_network_errors(monkeypatch):
    """Network exceptions should become clear RuntimeError messages."""

    def fake_post(url, headers, json, timeout):
        raise requests.exceptions.SSLError("tls failed")

    monkeypatch.setattr("requests.post", fake_post)
    client = LLMClient(
        LLMClientConfig(
            provider="gpt_responses",
            base_url="http://localhost:8000/v1",
            model_name="test-model",
            api_key="test-key",
        )
    )

    with pytest.raises(RuntimeError, match="LLM request error"):
        client.chat([LLMMessage(role="user", content="问题")])
