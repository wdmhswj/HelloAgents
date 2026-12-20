"""核心模块单元测试"""

from typing import Any, Dict, Iterator, List, Optional

from hello_agents import Config, HelloAgentsLLM, Message, SimpleAgent
from hello_agents.core import LLMException


class DummyLLM(HelloAgentsLLM):
    """用于本地单元测试的假 LLM"""

    def __init__(self) -> None:
        super().__init__(model="dummy-model", api_key="dummy-key", provider="dummy")
        self.last_messages: List[Dict[str, Any]] = []

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        self.last_messages = messages
        return f"echo: {messages[-1]['content']}"

    def stream_invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        self.last_messages = messages
        yield "hello "
        yield "world"


def test_config_from_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL_ID", "test-model")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("TEMPERATURE", "0.3")
    monkeypatch.setenv("MAX_TOKENS", "512")

    cfg = Config.from_env()
    assert cfg.default_model == "test-model"
    assert cfg.debug is True
    assert cfg.temperature == 0.3
    assert cfg.max_tokens == 512
    assert cfg.to_dict()["default_model"] == "test-model"


def test_message_to_dict_and_str() -> None:
    msg = Message(content="你好", role="user")
    assert msg.to_dict() == {"role": "user", "content": "你好"}
    assert str(msg) == "[user] 你好"
    assert msg.metadata == {}


def test_simple_agent_run_and_history_limit() -> None:
    llm = DummyLLM()
    config = Config(max_history_length=2)
    agent = SimpleAgent(name="tester", llm=llm, system_prompt="sys", config=config)

    assert agent.run("first") == "echo: first"
    assert llm.last_messages[0] == {"role": "system", "content": "sys"}
    assert len(agent.get_history()) == 2

    assert agent.run("second") == "echo: second"
    history = agent.get_history()
    assert len(history) == 2
    assert history[0].content == "second"
    assert history[1].content == "echo: second"

    agent.clear_history()
    assert agent.get_history() == []


def test_simple_agent_stream_run() -> None:
    llm = DummyLLM()
    agent = SimpleAgent(name="streamer", llm=llm)
    chunks = list(agent.stream_run("hi"))
    assert "".join(chunks) == "hello world"
    history = agent.get_history()
    assert len(history) == 2
    assert history[1].content == "hello world"


def test_llm_missing_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm = HelloAgentsLLM(model="m", api_key=None)
    # 无论是否已安装 openai，均应抛出 LLMException
    try:
        llm.invoke([{"role": "user", "content": "hi"}])
    except LLMException:
        return
    raise AssertionError("Expected LLMException")
