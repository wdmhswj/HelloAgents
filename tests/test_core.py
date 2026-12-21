"""核心模块单元测试"""

from typing import Any, Dict, Iterator, List, Optional

from hello_agents import (
    Config,
    HelloAgentsLLM,
    Message,
    SimpleAgent,
    Tool,
    ToolParameter,
    ToolRegistry,
)
from hello_agents.core import LLMException


class DummyLLM(HelloAgentsLLM):
    """用于本地单元测试的假 LLM"""

    def __init__(
        self,
        base_url: Optional[str] = None,
        session_id: Optional[str] = None,
        default_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            model="dummy-model",
            api_key="dummy-key",
            provider="dummy",
            base_url=base_url,
            session_id=session_id,
            default_headers=default_headers,
        )
        self.last_messages: List[Dict[str, Any]] = []
        self.captured_headers: List[Optional[Dict[str, str]]] = []

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        self.last_messages = messages
        self.captured_headers.append(kwargs.get("extra_headers"))
        return f"echo: {messages[-1]['content']}"

    def stream_invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        self.last_messages = messages
        self.captured_headers.append(kwargs.get("extra_headers"))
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


def test_llm_opencode_default_headers_auto_and_override(monkeypatch) -> None:
    monkeypatch.delenv("LLM_SESSION_ID", raising=False)

    llm1 = HelloAgentsLLM(
        model="m",
        api_key="k",
        base_url="https://opencode.ai/inference/go/openai/v1",
    )
    llm2 = HelloAgentsLLM(
        model="m",
        api_key="k",
        base_url="https://opencode.ai/inference/go/openai/v1",
    )
    h1 = llm1._build_default_headers()
    h2 = llm2._build_default_headers()
    assert h1["x-opencode-session"].startswith("ses_")
    assert (
        h1["x-opencode-session"]
        == llm1._build_default_headers()["x-opencode-session"]
    )
    assert h1["x-opencode-session"] != h2["x-opencode-session"]
    assert h1["User-Agent"].startswith("hello-agents/")

    # 显式 default_headers 与 session_id 优先级
    llm_explicit = HelloAgentsLLM(
        model="m",
        api_key="k",
        base_url="https://opencode.ai/inference/go/openai/v1",
        session_id="ses_should_not_override",
        default_headers={
            "X-OpenCode-Session": "ses_custom",
            "User-Agent": "my-agent/1.0",
        },
    )
    h_explicit = llm_explicit._build_default_headers()
    assert h_explicit["X-OpenCode-Session"] == "ses_custom"
    assert "x-opencode-session" not in h_explicit
    assert h_explicit["User-Agent"] == "my-agent/1.0"

    # 非 OpenCode 地址不自动注入 x-opencode-session
    llm_other = HelloAgentsLLM(
        model="m",
        api_key="k",
        base_url="https://api.openai.com/v1",
    )
    assert llm_other._build_default_headers() == {}

    # 环境变量 LLM_SESSION_ID 可被读取
    monkeypatch.setenv("LLM_SESSION_ID", "ses_from_env")
    llm_env = HelloAgentsLLM(
        model="m",
        api_key="k",
        base_url="https://opencode.ai/inference/go/openai/v1",
    )
    assert llm_env._build_default_headers()["x-opencode-session"] == "ses_from_env"


def test_agent_opencode_session_lifecycle(monkeypatch) -> None:
    monkeypatch.delenv("LLM_SESSION_ID", raising=False)
    shared_llm = DummyLLM(base_url="https://opencode.ai/inference/go/openai/v1")

    agent_a = SimpleAgent(name="A", llm=shared_llm)
    agent_b = SimpleAgent(name="B", llm=shared_llm)

    # 同会话多轮（含流式）复用相同 ID
    agent_a.run("turn 1")
    list(agent_a.stream_run("turn 2"))
    # 不同会话共享同一 LLM 时彼此隔离
    agent_b.run("other conv")

    h_a1, h_a2, h_b1 = shared_llm.captured_headers
    assert h_a1 is not None and h_a2 is not None and h_b1 is not None
    assert (
        h_a1["x-opencode-session"] == h_a2["x-opencode-session"] == agent_a.session_id
    )
    assert h_b1["x-opencode-session"] == agent_b.session_id
    assert agent_a.session_id != agent_b.session_id

    # clear_history(reset_session=False) 保留会话 ID
    old_id = agent_a.session_id
    agent_a.clear_history(reset_session=False)
    assert agent_a.session_id == old_id

    # clear_history() 默认轮换新会话 ID
    agent_a.clear_history()
    assert agent_a.session_id != old_id
    agent_a.run("new conv")
    assert shared_llm.captured_headers[-1] == {"x-opencode-session": agent_a.session_id}

    # 单次调用 extra_headers 覆盖优先级最高
    agent_a.run("once", extra_headers={"X-OpenCode-Session": "ses_once"})
    assert shared_llm.captured_headers[-1] == {"X-OpenCode-Session": "ses_once"}
    agent_a.run("back to conv")
    assert shared_llm.captured_headers[-1] == {"x-opencode-session": agent_a.session_id}


def test_agent_explicit_and_llm_explicit_session_precedence(monkeypatch) -> None:
    monkeypatch.delenv("LLM_SESSION_ID", raising=False)
    pinned_llm = DummyLLM(
        base_url="https://opencode.ai/inference/go/openai/v1",
        session_id="ses_llm_pinned",
    )

    # Agent 未显式指定时，尊重 LLM 的显式 session_id（不注入 extra_headers 覆盖它）
    agent_default = SimpleAgent(name="default", llm=pinned_llm)
    agent_default.run("hi")
    assert pinned_llm.captured_headers[-1] is None

    # Agent 显式指定 session_id（如跨进程续聊）时，覆盖 LLM 默认/显式 ID
    agent_resumed = SimpleAgent(name="resumed", llm=pinned_llm, session_id="ses_saved")
    agent_resumed.run("continue")
    assert pinned_llm.captured_headers[-1] == {"x-opencode-session": "ses_saved"}

    # 非 OpenCode LLM 且无显式 session_id 时不注入额外请求头
    other_llm = DummyLLM(base_url="https://api.openai.com/v1")
    agent_other = SimpleAgent(name="other", llm=other_llm)
    agent_other.run("hello")
    assert other_llm.captured_headers[-1] is None


class SequenceLLM(HelloAgentsLLM):
    """按预设序列返回响应并记录每次调用参数"""

    def __init__(
        self,
        responses: List[str],
        base_url: Optional[str] = None,
    ) -> None:
        super().__init__(
            model="seq-model",
            api_key="dummy-key",
            provider="dummy",
            base_url=base_url,
        )
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        self.calls.append(
            {
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "extra_headers": kwargs.get("extra_headers"),
            }
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _AddTool(Tool):
    def __init__(self) -> None:
        super().__init__(name="add", description="计算两个整数的和")

    def run(self, parameters: Dict[str, Any]) -> str:
        return str(int(parameters["a"]) + int(parameters["b"]))

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="a", type="integer", description="第一个加数"),
            ToolParameter(name="b", type="integer", description="第二个加数"),
        ]


def test_simple_agent_system_prompt_not_duplicated() -> None:
    registry = ToolRegistry()
    registry.register_tool(_AddTool())
    llm = DummyLLM()
    agent = SimpleAgent(name="helper", llm=llm, tool_registry=registry)

    agent.run("first")
    prompt_1 = llm.last_messages[0]["content"]
    assert "add" in prompt_1

    agent.run("second")
    prompt_2 = llm.last_messages[0]["content"]
    assert prompt_2 == prompt_1
    assert agent.system_prompt is None


def test_simple_agent_tool_call_roundtrip_and_session(monkeypatch) -> None:
    monkeypatch.delenv("LLM_SESSION_ID", raising=False)
    registry = ToolRegistry()
    registry.register_tool(_AddTool())
    llm = SequenceLLM(
        responses=[
            '我来计算一下：[TOOL_CALL:add:{"a": 2, "b": 3}]',
            "计算结果是 5",
        ],
        base_url="https://opencode.ai/inference/go/openai/v1",
    )
    agent = SimpleAgent(
        name="calc",
        llm=llm,
        config=Config(temperature=0.2, max_tokens=128),
        tool_registry=registry,
    )

    reply = agent.run("2 + 3 等于几？")
    assert reply == "计算结果是 5"
    assert len(llm.calls) == 2

    # 第二轮消息中包含工具返回结果，且每轮均保持相同参数与会话 ID
    turn2_messages = llm.calls[1]["messages"]
    assert any("5" in msg["content"] for msg in turn2_messages if msg["role"] == "user")
    assert llm.calls[0]["temperature"] == llm.calls[1]["temperature"] == 0.2
    assert llm.calls[0]["max_tokens"] == llm.calls[1]["max_tokens"] == 128
    assert llm.calls[0]["extra_headers"] == {"x-opencode-session": agent.session_id}
    assert llm.calls[1]["extra_headers"] == {"x-opencode-session": agent.session_id}

    # 历史仅记录用户提问与最终回复
    history = agent.get_history()
    assert len(history) == 2
    assert history[0].content == "2 + 3 等于几？"
    assert history[1].content == "计算结果是 5"


def test_simple_agent_invalid_tool_json_feedback() -> None:
    registry = ToolRegistry()
    registry.register_tool(_AddTool())
    llm = SequenceLLM(
        responses=[
            "[TOOL_CALL:add:{bad json}]",
            "参数格式有误，请重新说明。",
        ]
    )
    agent = SimpleAgent(name="calc", llm=llm, tool_registry=registry)

    reply = agent.run("算一下")
    assert reply == "参数格式有误，请重新说明。"
    assert len(llm.calls) == 2
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "参数解析失败" in feedback


def test_simple_agent_max_tool_iterations() -> None:
    registry = ToolRegistry()
    registry.register_tool(_AddTool())
    llm = SequenceLLM(responses=['[TOOL_CALL:add:{"a": 1, "b": 1}]'])
    agent = SimpleAgent(
        name="loop",
        llm=llm,
        tool_registry=registry,
        max_tool_iterations=2,
    )

    reply = agent.run("一直算")
    # 2 轮工具迭代 + 1 次超限兜底调用
    assert len(llm.calls) == 3
    assert reply == '[TOOL_CALL:add:{"a": 1, "b": 1}]'


def test_simple_agent_ignores_tool_call_without_registry() -> None:
    llm = SequenceLLM(responses=['[TOOL_CALL:add:{"a": 1, "b": 1}]'])
    agent = SimpleAgent(name="plain", llm=llm)

    reply = agent.run("test")
    assert len(llm.calls) == 1
    assert reply == '[TOOL_CALL:add:{"a": 1, "b": 1}]'
