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


class AddTool(Tool):
    """用于测试多参数工具调用的加法工具"""

    def __init__(self) -> None:
        super().__init__(name="add", description="计算两个整数的和")

    def run(self, parameters: Dict[str, Any]) -> str:
        a = int(parameters["a"])
        b = int(parameters["b"])
        return str(a + b)

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="a",
                type="integer",
                description="第一个加数",
                required=True,
            ),
            ToolParameter(
                name="b",
                type="integer",
                description="第二个加数",
                required=True,
            ),
        ]


def test_tool_registry_multi_parameters() -> None:
    registry = ToolRegistry()
    registry.register_tool(AddTool())

    # 1. 正常传入多参数字典
    assert registry.execute_tool("add", {"a": 2, "b": 3}) == "5"

    # 2. 缺少必需参数时，应返回可读的错误提示（不抛出未捕获异常）
    missing_result = registry.execute_tool("add", {"a": 2})
    assert "错误" in missing_result or "缺少" in missing_result

    # 3. 校验 OpenAI schema 导出与工具描述包含参数定义
    schema = registry.get_tool("add").to_openai_schema()
    assert schema["function"]["parameters"]["required"] == ["a", "b"]
    assert schema["function"]["parameters"]["properties"]["a"]["type"] == "integer"

    desc = registry.get_tools_description()
    assert "a (integer, 必填)" in desc
    assert "b (integer, 必填)" in desc