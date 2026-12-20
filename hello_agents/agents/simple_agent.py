"""简单对话 Agent 实现"""

from typing import Any, Dict, Iterator, List, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message


class SimpleAgent(Agent):
    """基础对话 Agent，维护多轮消息历史并支持流式输出"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        session_id: Optional[str] = None,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            session_id=session_id,
        )

    def _build_messages(self, input_text: str) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        for msg in self._history:
            messages.append(msg.to_dict())
        messages.append({"role": "user", "content": input_text})
        return messages

    def run(self, input_text: str, **kwargs: Any) -> str:
        """执行一次对话并记录到历史"""
        messages = self._build_messages(input_text)
        llm_kwargs = self._prepare_llm_kwargs(kwargs)
        response = self.llm.invoke(
            messages,
            temperature=llm_kwargs.pop("temperature", self.config.temperature),
            max_tokens=llm_kwargs.pop("max_tokens", self.config.max_tokens),
            **llm_kwargs,
        )
        self.add_message(Message(content=input_text, role="user"))
        self.add_message(Message(content=response, role="assistant"))
        return response

    def stream_run(self, input_text: str, **kwargs: Any) -> Iterator[str]:
        """流式执行对话并在结束后记录到历史"""
        messages = self._build_messages(input_text)
        llm_kwargs = self._prepare_llm_kwargs(kwargs)
        chunks: List[str] = []
        for chunk in self.llm.stream_invoke(
            messages,
            temperature=llm_kwargs.pop("temperature", self.config.temperature),
            max_tokens=llm_kwargs.pop("max_tokens", self.config.max_tokens),
            **llm_kwargs,
        ):
            chunks.append(chunk)
            yield chunk

        full_response = "".join(chunks)
        self.add_message(Message(content=input_text, role="user"))
        self.add_message(Message(content=full_response, role="assistant"))
