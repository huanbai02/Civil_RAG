"""LLM client abstractions for chat and responses-style model APIs.

This module owns model API calls for generation. It constructs requests from
typed messages, parses assistant responses, and records latency. It does not
perform retrieval, build prompts, or decide legal answer content.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import requests

from src.config import get_settings


@dataclass
class LLMMessage:
    """One chat message sent to a model API."""

    role: str
    content: str

    def to_dict(self) -> dict:
        """Convert the message into the JSON format expected by chat APIs."""
        return {"role": self.role, "content": self.content}


@dataclass
class LLMClientConfig:
    """Runtime configuration for the LLM client.

    The actual API key value may be supplied directly for tests, but production
    code should usually pass only the environment variable name through Settings.
    """

    provider: str
    base_url: str
    model_name: str
    api_key: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_seconds: int = 60


@dataclass
class LLMResponse:
    """Parsed model response returned by the LLM client."""

    content: str
    model_name: str
    latency_ms: float
    raw_response: dict


class LLMClient:
    """Small model client supporting chat-completions and responses endpoints."""

    def __init__(self, config: LLMClientConfig) -> None:
        """Store client configuration and validate required endpoint fields."""
        if not config.base_url:
            raise ValueError("LLM base_url must be configured before calling the model.")
        if not config.model_name:
            raise ValueError("LLM model_name must be configured before calling the model.")
        self.config = config

    def chat(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        """Send messages and return assistant content.

        Args:
            messages: Ordered model messages, usually system then user.

        Returns:
            Parsed response content with model name and latency.

        Raises:
            RuntimeError: If the HTTP request fails or the response schema lacks
                assistant text.
        """
        request_url, request_body = self._build_request(messages)
        start_time = time.perf_counter()
        try:
            response = requests.post(
                request_url,
                headers=self._headers(),
                json=request_body,
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"LLM request error for provider {self.config.provider}: {exc}") from exc
        latency_ms = (time.perf_counter() - start_time) * 1000

        if response.status_code < 200 or response.status_code >= 300:
            raise RuntimeError(f"LLM request failed with status {response.status_code}: {response.text}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"LLM response was not valid JSON: {response.text[:500]}") from exc
        content = self._extract_content(payload)
        return LLMResponse(
            content=content,
            model_name=self.config.model_name,
            latency_ms=latency_ms,
            raw_response=payload,
        )

    def _build_request(self, messages: Sequence[LLMMessage]) -> tuple[str, dict]:
        """Build provider-specific request URL and JSON payload."""
        provider = self.config.provider.lower()
        if provider == "gpt_responses":
            return self._responses_url(), {
                "model": self.config.model_name,
                "input": self._messages_to_responses_input(messages),
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_tokens,
            }
        return self._chat_completions_url(), {
            "model": self.config.model_name,
            "messages": [message.to_dict() for message in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

    def _extract_content(self, payload: dict) -> str:
        """Extract assistant content from supported provider response shapes."""
        provider = self.config.provider.lower()
        try:
            if provider == "gpt_responses":
                return extract_responses_text(payload)
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"LLM response missing assistant content: {payload}") from exc

    def _chat_completions_url(self) -> str:
        """Return the normalized chat completions endpoint URL."""
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            return base_url
        return f"{base_url}/chat/completions"

    def _responses_url(self) -> str:
        """Return the normalized responses endpoint URL."""
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/responses"):
            return base_url
        return f"{base_url}/responses"

    def _messages_to_responses_input(self, messages: Sequence[LLMMessage]) -> str:
        """Flatten chat messages into a readable Responses API input string."""
        return "\n\n".join(f"{message.role}: {message.content}" for message in messages)

    def _headers(self) -> dict:
        """Build HTTP headers without exposing the API key in logs or config files."""
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers


def extract_responses_text(payload: dict) -> str:
    """Extract text from common Responses API payload shapes.

    Args:
        payload: JSON response from a responses-style endpoint.

    Returns:
        Assistant text.

    Raises:
        KeyError: If no supported text field exists.
    """
    if payload.get("output_text"):
        return payload["output_text"]
    output_items = payload.get("output", [])
    for item in output_items:
        for content_item in item.get("content", []):
            if content_item.get("text"):
                return content_item["text"]
    raise KeyError("output_text")


def create_llm_client_from_settings() -> LLMClient:
    """Create the configured LLM client from Settings and environment variables."""
    settings = get_settings()
    api_key = os.getenv(settings.llm.api_key_env) if settings.llm.api_key_env else None
    return LLMClient(
        LLMClientConfig(
            provider=settings.llm.provider,
            base_url=settings.llm.base_url,
            model_name=settings.llm.model_name,
            api_key=api_key,
            temperature=settings.llm.temperature,
            max_tokens=settings.llm.max_tokens,
            timeout_seconds=settings.llm.timeout_seconds,
        )
    )
