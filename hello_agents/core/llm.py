"""LLM 客户端封装（OpenAI 兼容接口）"""

import os
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv

from .exceptions import LLMException


class HelloAgentsLLM:
    """统一的 LLM 调用封装，默认从环境变量读取配置。

    支持懒加载 OpenAI 客户端，以便在未安装 openai 或使用 Mock 时正常导入模块。
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        provider: str = "openai",
    ) -> None:
        load_dotenv()

        self.model = model or os.getenv("LLM_MODEL_ID") or "gpt-4o-mini"
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", "60"))
        self.provider = provider
        self._client: Any = None

    def _get_client(self) -> Any:
        """懒初始化 OpenAI 客户端"""
        if self._client is not None:
            return self._client

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMException(
                "未安装 openai 依赖，请先执行: pip install -e ."
            ) from exc

        if not self.api_key:
            raise LLMException("缺少 LLM_API_KEY，请在 .env 或初始化参数中提供。")

        client_kwargs: Dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": self.timeout,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self._client = OpenAI(**client_kwargs)
        return self._client

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """非流式调用 LLM"""
        client = self._get_client()
        params: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            **kwargs,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        try:
            response = client.chat.completions.create(**params)
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise LLMException(f"LLM 调用失败: {exc}") from exc

    def stream_invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """流式调用 LLM"""
        client = self._get_client()
        params: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            **kwargs,
        }
        if max_tokens is not None:
            params["max_tokens"] = max_tokens

        try:
            stream = client.chat.completions.create(**params)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except Exception as exc:
            raise LLMException(f"LLM 流式调用失败: {exc}") from exc
