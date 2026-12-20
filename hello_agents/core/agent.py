"""Agent 抽象基类"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional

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
    ) -> None:
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history: List[Message] = []

    @abstractmethod
    def run(self, input_text: str, **kwargs: Any) -> str:
        """运行 Agent 并返回最终响应"""

    def add_message(self, message: Message) -> None:
        """向历史记录追加消息，并按配置上限裁剪"""
        self._history.append(message)
        max_len = self.config.max_history_length
        if max_len > 0 and len(self._history) > max_len:
            self._history = self._history[-max_len:]

    def clear_history(self) -> None:
        """清空历史记录"""
        self._history.clear()

    def get_history(self) -> List[Message]:
        """返回历史记录副本"""
        return self._history.copy()

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"

    def __repr__(self) -> str:
        return self.__str__()
