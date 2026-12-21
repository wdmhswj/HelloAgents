"""简单对话 Agent 实现"""

import json
import re
from typing import Any, Dict, Iterator, List, Optional

from ..core.agent import Agent
from ..core.config import Config
from ..core.llm import HelloAgentsLLM
from ..core.message import Message
from ..tools.registry import ToolRegistry


class SimpleAgent(Agent):
    """基础对话 Agent，维护多轮消息历史并支持流式输出"""

    def __init__(
        self,
        name: str,
        llm: HelloAgentsLLM,
        system_prompt: Optional[str] = None,
        config: Optional[Config] = None,
        tool_registry: Optional['ToolRegistry'] = None,
        enable_tool_calling: bool = True,
        max_tool_iterations: int = 3,
        session_id: Optional[str] = None,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=system_prompt,
            config=config,
            session_id=session_id,
        )
        self.enable_tool_calling = enable_tool_calling and tool_registry is not None
        self.tool_registry = tool_registry
        self.max_tool_iterations = max_tool_iterations

    def _build_messages(self, input_text: str) -> List[Dict[str, str]]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self._build_system_prompt()}
        ]
        for msg in self._history:
            messages.append(msg.to_dict())
        messages.append({"role": "user", "content": input_text})
        return messages

    def _build_system_prompt(self) -> str:
        base_prompt = self.system_prompt or "你是一个高效有用的 AI 智能助手。"
        # 是否启用工具调用
        if not self.enable_tool_calling or not self.tool_registry:
            return base_prompt
        # 工具描述
        tools_desc = self.tool_registry.get_tools_description()
        if tools_desc == "暂无可用工具":
            return base_prompt

        tools_section = (
            "\n\n## 可用工具\n"
            "你可以使用以下工具来帮助回答问题：\n"
            f"{tools_desc}\n\n"
            "## 工具调用格式\n"
            "需要使用工具时，请严格使用以下格式（参数必须是合法 JSON 对象）：\n"
            "`[TOOL_CALL:{tool_name}:{json_parameters}]`\n\n"
            "示例：\n"
            '- 多个参数：`[TOOL_CALL:add:{"a": 2, "b": 3}]`\n'
            "- 记忆工具：`[TOOL_CALL:memory:"
            '{"action": "add", "content": "用户叫李明，做 Python 开发"}]`\n'
            '- 单文本参数：`[TOOL_CALL:search:{"query": "Python 编程"}]`\n\n'
            "### 重要提示\n"
            "- JSON 键名和字符串必须使用双引号\n"
            "- 参数名必须与工具定义一致；数字和布尔值保持原生 JSON 类型\n"
            "- 工具执行结果会自动回填，收到后再基于结果回答用户\n"
        )

        return base_prompt + tools_section

    def _parse_parameters(self, param_str: str) -> Dict[str, Any]:
        """解析工具调用中的 JSON 参数字符串为字典"""
        try:
            parsed = json.loads(param_str)
        except json.JSONDecodeError as exc:
            raise ValueError(f"参数解析失败，请输出合法 JSON 对象: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("参数解析失败，参数必须是 JSON 对象")
        return parsed

    def _parse_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """解析文本中的工具调用"""
        pattern = r"\[TOOL_CALL:([^:]+):([^\]]+)\]"
        matches = re.findall(pattern, text)

        tool_calls: List[Dict[str, Any]] = []
        for tool_name, parameters in matches:
            raw_params = parameters.strip()
            call: Dict[str, Any] = {
                "tool_name": tool_name.strip(),
                "original": f"[TOOL_CALL:{tool_name}:{parameters}]",
            }
            try:
                call["parameters"] = self._parse_parameters(raw_params)
            except ValueError as exc:
                call["error"] = str(exc)
            tool_calls.append(call)

        return tool_calls

    def run(self, input_text: str, **kwargs: Any) -> str:
        """执行一次对话并记录到历史"""
        messages = self._build_messages(input_text)
        llm_kwargs = self._prepare_llm_kwargs(kwargs)
        llm_kwargs.setdefault("temperature", self.config.temperature)
        llm_kwargs.setdefault("max_tokens", self.config.max_tokens)

        # 迭代处理，支持多轮工具调用
        current_iteration = 0
        final_response = ""

        while current_iteration < self.max_tool_iterations:
            # 调用 LLM
            response = self.llm.invoke(messages, **llm_kwargs)

            # 检查是否有工具调用
            tool_calls = (
                self._parse_tool_calls(response)
                if self.enable_tool_calling and self.tool_registry
                else []
            )

            if tool_calls:
                messages.append({"role": "assistant", "content": response})
                tool_results: List[str] = []

                for call in tool_calls:
                    if "error" in call:
                        result = f"错误：工具 '{call['tool_name']}' {call['error']}"
                    else:
                        result = self.tool_registry.execute_tool(
                            call["tool_name"], call["parameters"]
                        )
                    tool_results.append(result)

                tool_results_text = "\n\n".join(tool_results)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"工具执行结果：\n{tool_results_text}\n\n"
                            "请基于这些结果给出完整的回答。"
                        ),
                    }
                )

                current_iteration += 1
                continue

            # 没有工具调用，这是最终回答
            final_response = response
            break

        # 如果超过最大迭代次数，获取最后一次回答
        if current_iteration >= self.max_tool_iterations and not final_response:
            final_response = self.llm.invoke(messages, **llm_kwargs)

        # 保存到历史记录
        self.add_message(Message(content=input_text, role="user"))
        self.add_message(Message(content=final_response, role="assistant"))

        return final_response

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
