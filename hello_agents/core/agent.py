"""Agent 抽象基类"""

import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .config import Config
from .llm import HelloAgentsLLM
from .message import Message


class Agent(ABC):
    """所有 Agent 范式的统一基类"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._has_explicit_session = session_id is not None
        self._session_id = session_id or f"ses_{uuid.uuid4().hex}"
        self._history: List[Message] = []

    @property
    def session_id(self) -> str:
        """当前对话会话 ID"""
        return self._session_id

    def _prepare_llm_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """合并对话级请求头（如 OpenCode 的 x-opencode-session）"""
        prepared = dict(kwargs)
        resolved = self.llm.resolve_extra_headers(
            self._session_id,
            prepared.get("extra_headers"),
            is_explicit=self._has_explicit_session,
        )
        if resolved is not None:
            prepared["extra_headers"] = resolved
        return prepared

    @abstractmethod
    def run(self, input_text: str, **kwargs: Any) -> str:
        """运行 Agent 并返回最终响应"""

    def add_message(self, message: Message) -> None:
        """向历史记录追加消息，并按配置上限裁剪"""
        self._history.append(message)
        max_len = self.config.max_history_length
        if max_len > 0 and len(self._history) > max_len:
            self._history = self._history[-max_len:]

    def clear_history(self, reset_session: bool = True) -> None:
        """清空历史记录；默认同时轮换为新的会话 ID"""
        self._history.clear()
        if reset_session:
            self._session_id = f"ses_{uuid.uuid4().hex}"

    def get_history(self) -> List[Message]:
        """返回历史记录副本"""
        return self._history.copy()

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"

    def __repr__(self) -> str:
        return self.__str__()
