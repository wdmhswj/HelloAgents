"""第八章：记忆与检索（Memory & RAG）综合示例

运行方式：
- 离线验证（零外部依赖、无需 API Key）：
  python examples/chapter08_memory_rag.py --offline
- 真实 LLM 在线演示（需在 .env 配置 LLM_MODEL_ID / LLM_API_KEY / LLM_BASE_URL）：
  python examples/chapter08_memory_rag.py --live
"""

import argparse
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from hello_agents import HelloAgentsLLM, SimpleAgent, ToolRegistry
from hello_agents.tools import MemoryTool, RAGTool


class _OfflineDemoLLM(HelloAgentsLLM):
    """用于离线演示的脚本化假 LLM。"""

    def __init__(self, responses: List[str]) -> None:
        super().__init__(model="offline-demo", api_key="offline", provider="offline")
        self._responses = list(responses)
        self._index = 0

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        reply = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return reply


def demo_offline_check() -> None:
    """离线闭环演示：内存 SQLite + MemoryTool + RAGTool + 命名空间隔离。"""
    print("=== 离线演示：Memory + RAG 全链路 ===")
    memory_tool = MemoryTool(user_id="offline_user", db_path=":memory:")
    rag_llm = _OfflineDemoLLM(
        responses=[
            "Python 由 Guido van Rossum 发明，1991 年首次发布 [1]。",
        ]
    )
    rag_tool = RAGTool(db_path=":memory:", llm=rag_llm)

    try:
        # 1. 向两个不同命名空间写入知识，演示隔离
        print(
            rag_tool.run(
                {
                    "action": "add_text",
                    "document_id": "python_intro",
                    "namespace": "tech",
                    "text": (
                        "Python 是一种高级编程语言，由 Guido van Rossum 开发，"
                        "1991 年首次发布，广泛应用于 Web、数据科学与 AI。"
                    ),
                }
            )
        )
        print(
            rag_tool.run(
                {
                    "action": "add_text",
                    "document_id": "recipe_note",
                    "namespace": "life",
                    "text": "番茄炒蛋需要番茄、鸡蛋和适量食盐。",
                }
            )
        )
        print(rag_tool.run({"action": "stats", "namespace": "tech"}))
        print(
            rag_tool.run(
                {
                    "action": "search",
                    "namespace": "tech",
                    "query": "番茄炒蛋",
                }
            )
        )
        print(
            "\n[RAG ask]\n"
            + rag_tool.run(
                {
                    "action": "ask",
                    "namespace": "tech",
                    "question": "Python 是谁发明的？",
                }
            )
        )

        # 2. 通过 SimpleAgent + ToolRegistry 组合调用 MemoryTool 和 RAGTool
        registry = ToolRegistry()
        registry.register_tool(memory_tool)
        registry.register_tool(rag_tool)
        agent_llm = _OfflineDemoLLM(
            responses=[
                (
                    '[TOOL_CALL:memory:{"action": "add", '
                    '"content": "用户王小明正在学习 Python 数据科学", '
                    '"memory_type": "semantic", "importance": 0.9}]'
                ),
                "已记住你是王小明，正在学习 Python 数据科学。",
                (
                    '[TOOL_CALL:memory:{"action": "search", "query": "王小明"}]'
                    '\n[TOOL_CALL:rag:{"action": "search", '
                    '"namespace": "tech", "query": "Python 首次发布"}]'
                ),
                "王小明你好！Python 于 1991 年首次发布，非常适合数据科学学习。",
            ]
        )
        agent = SimpleAgent(name="组合助手", llm=agent_llm, tool_registry=registry)
        print("\n[Turn 1]", agent.run("我叫王小明，正在学习 Python 数据科学。"))
        agent.clear_history()
        print("[Turn 2]", agent.run("我是谁？顺便介绍一下 Python 的发布时间。"))
    finally:
        memory_tool.close()
        rag_tool.close()


def demo_memory_agent() -> None:
    """演示 1：SimpleAgent + MemoryTool 在线记忆助手。"""
    print("\n=== 演示 1：在线记忆助手 ===")
    llm = HelloAgentsLLM()
    memory_tool = MemoryTool(user_id="demo_ch08_user")
    registry = ToolRegistry()
    registry.register_tool(memory_tool)
    agent = SimpleAgent(
        name="记忆助手",
        llm=llm,
        tool_registry=registry,
        system_prompt=(
            "你是一个具备长期记忆的助手。遇到用户个人信息或职业背景时，"
            "请调用 memory 工具并以 memory_type='semantic' 持久化存储；"
            "需要回忆背景时优先使用简短关键词搜索或调用 action='summary' 查看摘要。"
        ),
    )
    try:
        for text in [
            "你好！我叫李明，是一名 Python 后端工程师。",
            "你还记得我的名字和职业吗？",
        ]:
            print(f"用户: {text}")
            print(f"助手: {agent.run(text)}\n")
    finally:
        memory_tool.close()


def demo_rag_agent() -> None:
    """演示 2：SimpleAgent + RAGTool 在线知识检索助手。"""
    print("\n=== 演示 2：在线知识检索助手 ===")
    llm = HelloAgentsLLM()
    rag_tool = RAGTool(
        knowledge_base_path="./knowledge_base",
        rag_namespace="ml_demo",
        llm=llm,
    )
    registry = ToolRegistry()
    registry.register_tool(rag_tool)
    agent = SimpleAgent(
        name="知识助手",
        llm=llm,
        tool_registry=registry,
        system_prompt=(
            "你是专业知识助手。回答技术问题前请调用 rag 工具检索知识库，"
            "并严格基于检索结果回答。"
        ),
    )
    try:
        rag_tool.run(
            {
                "action": "add_text",
                "document_id": "ml_basics",
                "text": (
                    "机器学习主要包括监督学习、无监督学习和强化学习。"
                    "常用 Python 库有 scikit-learn、pandas、numpy。"
                ),
            }
        )
        print("助手:", agent.run("机器学习主要有哪三种类型？"))
    finally:
        rag_tool.close()


def demo_combined_assistant() -> None:
    """演示 3：MemoryTool + RAGTool 在线组合助手。"""
    print("\n=== 演示 3：在线 Memory + RAG 组合助手 ===")
    llm = HelloAgentsLLM()
    memory_tool = MemoryTool(user_id="demo_combo_user")
    rag_tool = RAGTool(
        knowledge_base_path="./knowledge_base",
        rag_namespace="combo_demo",
        llm=llm,
    )
    registry = ToolRegistry()
    registry.register_tool(memory_tool)
    registry.register_tool(rag_tool)
    agent = SimpleAgent(
        name="超级助手",
        llm=llm,
        tool_registry=registry,
        system_prompt=(
            "你同时具备记忆(memory)和知识库检索(rag)能力。"
            "结合用户背景记忆与知识库内容提供个性化回答。"
        ),
    )
    try:
        rag_tool.run(
            {
                "action": "add_text",
                "document_id": "python_path",
                "text": (
                    "初学者 Python 学习路径：基础语法 -> 数据结构 -> "
                    "面向对象编程 -> 标准库 -> 第三方库 -> 项目实践。"
                ),
            }
        )
        for text in [
            "我是王小明，已经掌握了 Python 基础语法。",
            "根据我的进度，下一步该学什么？",
        ]:
            print(f"用户: {text}")
            print(f"助手: {agent.run(text)}\n")
    finally:
        memory_tool.close()
        rag_tool.close()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="第八章：记忆与检索示例")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="运行离线闭环演示")
    mode.add_argument("--live", action="store_true", help="运行真实 LLM 在线演示")
    args = parser.parse_args()

    has_api_key = bool(os.getenv("LLM_API_KEY"))
    if args.live or (not args.offline and has_api_key):
        demo_memory_agent()
        demo_rag_agent()
        demo_combined_assistant()
    else:
        if not args.offline:
            print("未检测到 LLM_API_KEY，自动切换为离线演示模式。\n")
        demo_offline_check()


if __name__ == "__main__":
    main()
