"""聊天模型和 Responses 风格模型 API 的 LLM client 抽象。

本模块负责生成阶段的模型 API 调用：根据类型明确的消息构造请求、解析助手回答，
并记录调用延迟。本模块不执行检索、不构建 prompt，也不决定法律回答内容。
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
    """发送给模型 API 的一条聊天消息。"""

    role: str
    content: str

    def to_dict(self) -> dict:
        """转换为 chat API 期望的 JSON 消息格式。"""
        return {"role": self.role, "content": self.content}


@dataclass
class LLMClientConfig:
    """LLM client 的运行时配置。

    测试中可以直接传入 API key；正式运行时通常只应通过 Settings 传入环境变量名，
    再由本模块从环境变量读取真实密钥，避免把敏感信息写入配置文件或代码。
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
    """LLM client 解析后的模型响应。"""

    content: str
    model_name: str
    latency_ms: float
    raw_response: dict


class LLMClient:
    """支持 chat-completions 和 responses endpoint 的轻量模型客户端。"""

    def __init__(self, config: LLMClientConfig) -> None:
        """保存客户端配置，并校验调用模型所需的 endpoint 字段。"""
        if not config.base_url:
            raise ValueError("LLM base_url must be configured before calling the model.")
        if not config.model_name:
            raise ValueError("LLM model_name must be configured before calling the model.")
        self.config = config

    def chat(self, messages: Sequence[LLMMessage]) -> LLMResponse:
        """发送模型消息并返回助手回答。

        参数：
            messages: 有序模型消息，通常依次为 system 和 user。

        返回：
            包含回答文本、模型名称和延迟的解析后响应。

        异常：
            RuntimeError: HTTP 请求失败，或响应结构中缺少助手文本。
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
        """根据 provider 构建请求 URL 和 JSON payload。"""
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
        """从已支持的 provider 响应结构中抽取助手文本。"""
        provider = self.config.provider.lower()
        try:
            if provider == "gpt_responses":
                return extract_responses_text(payload)
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"LLM response missing assistant content: {payload}") from exc

    def _chat_completions_url(self) -> str:
        """返回规范化后的 chat completions endpoint URL。"""
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            return base_url
        return f"{base_url}/chat/completions"

    def _responses_url(self) -> str:
        """返回规范化后的 responses endpoint URL。"""
        base_url = self.config.base_url.rstrip("/")
        if base_url.endswith("/responses"):
            return base_url
        return f"{base_url}/responses"

    def _messages_to_responses_input(self, messages: Sequence[LLMMessage]) -> str:
        """将聊天消息展开为 Responses API 可读的输入字符串。"""
        return "\n\n".join(f"{message.role}: {message.content}" for message in messages)

    def _headers(self) -> dict:
        """构造 HTTP headers，避免在日志或配置文件中暴露 API key。"""
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers


def extract_responses_text(payload: dict) -> str:
    """从常见 Responses API payload 结构中抽取文本。

    参数：
        payload: responses 风格 endpoint 返回的 JSON 响应。

    返回：
        助手文本。

    异常：
        KeyError: 响应中不存在已支持的文本字段。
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
    """根据 Settings 和环境变量创建配置好的 LLM client。"""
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
