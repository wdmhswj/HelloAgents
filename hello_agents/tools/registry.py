"""工具注册表"""

from typing import Any, Callable, Dict, List, Optional, Union

from .base import Tool


class ToolRegistry:
    """管理 Tool 对象和函数式工具的注册、查询与执行"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self._functions: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, tool: Tool) -> None:
        """注册 Tool 对象"""
        self._tools[tool.name] = tool

    def register_function(
        self,
        name: str,
        description: str,
        func: Callable[[str], str],
    ) -> None:
        """直接注册函数作为轻量工具"""
        self._functions[name] = {
            "description": description,
            "func": func,
        }

    def unregister(self, name: str) -> bool:
        """注销指定工具，返回是否成功移除"""
        if name in self._tools:
            del self._tools[name]
            return True
        if name in self._functions:
            del self._functions[name]
            return True
        return False

    def get_tool(self, name: str) -> Optional[Tool]:
        """获取 Tool 对象"""
        return self._tools.get(name)

    def get_function(self, name: str) -> Optional[Callable[[str], str]]:
        """获取函数式工具"""
        info = self._functions.get(name)
        return info["func"] if info else None

    def execute_tool(self, name: str, params: Union[str, Dict[str, Any]]) -> str:
        """按名称执行工具"""
        if name in self._tools:
            try:
                if isinstance(params, str):
                    params = {"input": params}
                tool = self._tools[name]
                if not tool.validate_parameters(params):
                    return f"错误：执行工具 '{name}' 时缺少必需参数。" 
                return tool.run(params)
            except Exception as exc:
                return f"错误：执行工具 '{name}' 时发生异常: {exc}"

        if name in self._functions:
            try:
                input_text = (
                    params if isinstance(params, str) else params.get("input", "")
                )
                return self._functions[name]["func"](input_text)
            except Exception as exc:
                return f"错误：执行工具 '{name}' 时发生异常: {exc}"

        return f"错误：未找到名为 '{name}' 的工具。"

    def get_tools_description(self) -> str:
        """返回供提示词使用的工具描述列表（包含 Tool 参数定义）"""
        descriptions: List[str] = []
        for tool in self._tools.values():
            descriptions.append(f"- {tool.name}: {tool.description}")
            for param in tool.get_parameters():
                req_label = "必填" if param.required else "可选"
                default_info = (
                    f", 默认: {param.default}" if param.default is not None else ""
                )
                descriptions.append(
                    f"  - {param.name} ({param.type}, {req_label}{default_info}): "
                    f"{param.description}"
                )
        for name, info in self._functions.items():
            descriptions.append(f"- {name}: {info['description']}")
        return "\n".join(descriptions) if descriptions else "暂无可用工具"

    def list_tools(self) -> List[str]:
        """列出全部工具名称"""
        return list(self._tools.keys()) + list(self._functions.keys())

    def get_all_tools(self) -> List[Tool]:
        """获取全部 Tool 对象"""
        return list(self._tools.values())

    def clear(self) -> None:
        """清空全部已注册工具"""
        self._tools.clear()
        self._functions.clear()


global_registry = ToolRegistry()
