"""工具系统单元测试"""

from typing import Any, Dict, List

from hello_agents import Tool, ToolParameter, ToolRegistry


class EchoTool(Tool):
    def __init__(self) -> None:
        super().__init__(name="echo", description="原样返回输入文本")

    def run(self, parameters: Dict[str, Any]) -> str:
        return str(parameters.get("input", ""))

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="input",
                type="string",
                description="输入文本",
                required=True,
            )
        ]


def test_tool_schema_and_validation() -> None:
    tool = EchoTool()
    assert tool.validate_parameters({"input": "abc"}) is True
    assert tool.validate_parameters({}) is False

    schema = tool.to_openai_schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "echo"
    assert schema["function"]["parameters"]["required"] == ["input"]


def test_tool_registry_lifecycle() -> None:
    registry = ToolRegistry()
    registry.register_tool(EchoTool())
    registry.register_function("upper", "转为大写", lambda s: s.upper())

    assert sorted(registry.list_tools()) == ["echo", "upper"]
    assert registry.execute_tool("echo", "hello") == "hello"
    assert registry.execute_tool("upper", "hello") == "HELLO"
    assert "未找到" in registry.execute_tool("missing", "x")
    assert "echo" in registry.get_tools_description()

    assert registry.unregister("echo") is True
    assert registry.unregister("nonexistent") is False

    registry.clear()
    assert registry.list_tools() == []
    assert registry.get_tools_description() == "暂无可用工具"
