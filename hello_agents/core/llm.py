"""LLM 客户端封装（OpenAI 兼容接口）"""

import os
import uuid
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv

from ..version import __version__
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
        session_id: Optional[str] = None,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        load_dotenv()

        self.model = model or os.getenv("LLM_MODEL_ID") or "gpt-4o-mini"
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", "60"))
        self.provider = provider
        self.session_id = session_id or os.getenv("LLM_SESSION_ID")
        self._explicit_headers: Dict[str, str] = dict(default_headers or {})
        self._is_opencode = bool(
            self.base_url and "opencode.ai" in self.base_url.lower()
        )
        self._has_explicit_session = bool(self.session_id) or self._has_header(
            "x-opencode-session"
        )

        # 对 OpenCode 网关，若未显式指定会话 ID，则为当前实例生成唯一且稳定的会话 ID
        if self._is_opencode and not self._has_explicit_session:
            self.session_id = f"ses_{uuid.uuid4().hex}"

        self._client: Any = None

    @property
    def is_opencode(self) -> bool:
        """当前 LLM 是否指向 OpenCode 网关"""
        return self._is_opencode

    def _has_header(self, name: str) -> bool:
        target = name.lower()
        return any(k.lower() == target for k in self._explicit_headers)

    def _build_default_headers(self) -> Dict[str, str]:
        """构建默认请求头（包含可选的 x-opencode-session 与 User-Agent）"""
        headers = dict(self._explicit_headers)

        if self.session_id and not self._has_header("x-opencode-session"):
            headers["x-opencode-session"] = self.session_id

        if self._is_opencode and not self._has_header("user-agent"):
            headers["User-Agent"] = f"hello-agents/{__version__}"

        return headers

    def resolve_extra_headers(
        self,
        session_id: Optional[str],
        extra_headers: Optional[Dict[str, str]] = None,
        *,
        is_explicit: bool = False,
    ) -> Optional[Dict[str, str]]:
        """解析单次对话请求的额外请求头，确保 OpenCode 会话隔离。

        优先级：
        1. 单次调用 extra_headers 中的 x-opencode-session
        2. Agent 显式传入的 session_id（is_explicit=True）
        3. HelloAgentsLLM 显式配置的 session_id / LLM_SESSION_ID / default_headers
        4. OpenCode 场景下自动使用 Agent 独立生成的 session_id
        """
        headers = dict(extra_headers or {})
        if any(k.lower() == "x-opencode-session" for k in headers):
            return headers

        should_attach = is_explicit or (
            self._is_opencode and not self._has_explicit_session and bool(session_id)
        )
        if should_attach and session_id:
            headers["x-opencode-session"] = session_id

        return headers or None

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

        headers = self._build_default_headers()
        if headers:
            client_kwargs["default_headers"] = headers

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
