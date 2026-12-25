"""RAG 检索流水线与工具单元测试"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from hello_agents import HelloAgentsLLM, SimpleAgent, ToolRegistry
from hello_agents.memory import (
    Document,
    DocumentProcessor,
    RAGPipeline,
    SQLiteDocumentStore,
    load_document,
)
from hello_agents.tools import MemoryTool, RAGTool


class _ScriptedLLM(HelloAgentsLLM):
    """按预设序列返回回复并记录所有调用消息。"""

    def __init__(self, responses: List[str]) -> None:
        super().__init__(model="scripted", api_key="dummy", provider="dummy")
        self._responses = list(responses)
        self.calls: List[List[Dict[str, Any]]] = []

    def invoke(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


def test_document_loader_and_processor(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("第一段内容。\n\n第二段内容。", encoding="utf-8")
    caller_meta = {"tag": "demo"}

    doc = load_document(str(txt_file), metadata=caller_meta)
    assert doc.doc_id
    assert doc.source == str(txt_file)
    assert doc.metadata["file_name"] == "notes.txt"
    assert "file_name" not in caller_meta  # 不原地修改调用方字典

    md_file = tmp_path / "guide.md"
    md_file.write_text("# 标题\n\n这是 Markdown 文档。", encoding="utf-8")
    md_doc = load_document(str(md_file), doc_id="md_1")
    assert md_doc.doc_id == "md_1"

    with pytest.raises(FileNotFoundError):
        load_document(str(tmp_path / "missing.txt"))

    bad_file = tmp_path / "archive.bin"
    bad_file.write_bytes(b"123")
    with pytest.raises(ValueError, match="暂不支持的文件格式"):
        load_document(str(bad_file))

    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    with patch.dict(sys.modules, {"pypdf": None}):
        with pytest.raises(ImportError, match="pypdf"):
            load_document(str(pdf_file))

    # 切块参数校验
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=0)
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=10, chunk_overlap=10)

    # 滑动窗口切块与超长单行硬切
    processor = DocumentProcessor(chunk_size=20, chunk_overlap=5)
    assert processor.split_text("   ") == []
    long_line = "A" * 55
    pieces = processor.split_text(long_line)
    assert len(pieces) >= 3
    assert all(len(p) <= 20 for p in pieces)

    chunks = processor.process_documents(
        [Document(content="甲乙丙丁戊己庚辛。\n\n壬癸子丑寅卯辰巳。", doc_id="d1")]
    )
    assert chunks
    assert all(c.doc_id == "d1" and c.chunk_id for c in chunks)
    assert chunks[0].metadata["total_chunks"] == len(chunks)


def test_sqlite_document_store_persistence_and_namespaces(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "rag.db"
    store = SQLiteDocumentStore(db_path=str(db_file))
    try:
        store.upsert_document("d1", namespace="ns_a", source="a.md")
        inserted = store.replace_document_chunks(
            "d1",
            "ns_a",
            [
                {
                    "chunk_id": "c1",
                    "chunk_index": 0,
                    "content": "old chunk 1",
                    "embedding": [1.0, 0.0],
                    "metadata": {"k": 1},
                },
                {
                    "chunk_id": "c2",
                    "chunk_index": 1,
                    "content": "old chunk 2",
                    "embedding": [0.0, 1.0],
                    "metadata": {"k": 2},
                },
            ],
        )
        assert inserted == 2

        # 重新替换 chunks 时应清除旧块（不残留 c2）
        store.replace_document_chunks(
            "d1",
            "ns_a",
            [
                {
                    "chunk_id": "c1",
                    "chunk_index": 0,
                    "content": "new chunk 1",
                    "embedding": [0.5, 0.5],
                    "metadata": {"k": 3},
                }
            ],
        )
        assert len(store.get_chunks(namespace="ns_a", doc_id="d1")) == 1

        store.upsert_document("d1", namespace="ns_b", source="b.md")
        store.replace_document_chunks(
            "d1",
            "ns_b",
            [
                {
                    "chunk_id": "b1",
                    "chunk_index": 0,
                    "content": "other ns chunk",
                    "embedding": [1.0, 0.0],
                    "metadata": {},
                }
            ],
        )
        assert store.list_namespaces() == ["ns_a", "ns_b"]
        assert store.get_stats("ns_a")["documents_count"] == 1
        assert store.get_stats("ns_a")["chunks_count"] == 1
        assert store.clear_namespace("ns_b") == 1
        assert store.get_stats("ns_b")["documents_count"] == 0
        assert store.get_stats("ns_a")["chunks_count"] == 1
    finally:
        store.close()

    reopened = SQLiteDocumentStore(db_path=str(db_file))
    try:
        chunks = reopened.get_chunks(namespace="ns_a")
        assert len(chunks) == 1
        assert chunks[0]["content"] == "new chunk 1"
        assert chunks[0]["source"] == "a.md"
        assert reopened.delete_document("d1", namespace="ns_a") is True
        assert reopened.delete_document("d1", namespace="ns_a") is False
    finally:
        reopened.close()


def test_rag_pipeline_add_search_and_ask(tmp_path: Path) -> None:
    db_file = tmp_path / "rag.db"
    md_file = tmp_path / "python.md"
    md_file.write_text(
        "Python 是一种高级编程语言，由 Guido van Rossum 在 1991 年首次发布。",
        encoding="utf-8",
    )

    llm = _ScriptedLLM(responses=["Python 由 Guido van Rossum 发明 [1]。"])
    store = SQLiteDocumentStore(db_path=str(db_file))
    pipe_tech = RAGPipeline(namespace="tech", store=store, llm=llm)
    pipe_life = RAGPipeline(namespace="life", store=store, llm=llm)
    try:
        info_doc = pipe_tech.add_document(str(md_file), doc_id="py_doc")
        assert info_doc["chunks_count"] == 1
        pipe_tech.add_text(
            "SQLite is a lightweight embedded relational database.",
            doc_id="sqlite_doc",
        )
        pipe_life.add_text("西红柿炒鸡蛋需要鸡蛋和西红柿。", doc_id="recipe")

        # 中英文检索与命名空间隔离
        zh_hits = pipe_tech.search("Python 首次发布", limit=3)
        assert zh_hits and zh_hits[0].doc_id == "py_doc"
        en_hits = pipe_tech.search("embedded relational database", limit=3)
        assert en_hits and en_hits[0].doc_id == "sqlite_doc"
        assert pipe_life.search("Python 首次发布", limit=3) == []
        assert pipe_tech.search("西红柿炒鸡蛋", limit=3) == []
        assert pipe_tech.search("", limit=3) == []
        assert pipe_tech.search("Python", limit=0) == []

        # ask 无命中时不触发 LLM
        no_hit = pipe_tech.ask("量子纠缠是什么？")
        assert no_hit["hits"] == []
        assert "未找到" in no_hit["answer"]
        assert len(llm.calls) == 0

        # ask 命中时将片段注入提示词并附加参考来源
        res = pipe_tech.ask("Python 是谁发明的？", include_citations=True)
        assert len(llm.calls) == 1
        user_prompt = llm.calls[0][-1]["content"]
        assert "Guido van Rossum" in user_prompt
        assert "参考来源：" in res["answer"]
        assert str(md_file) in res["citations"][0]

        with pytest.raises(ValueError, match="不能为空"):
            pipe_tech.add_text("   ")

        # clear 只清空当前命名空间
        assert pipe_life.clear() == 1
        assert pipe_life.get_stats()["chunks_count"] == 0
        assert pipe_tech.get_stats()["chunks_count"] == 2
    finally:
        pipe_tech.close()
        pipe_life.close()
        store.close()


def test_rag_tool_actions_and_guards(tmp_path: Path) -> None:
    md_file = tmp_path / "doc.md"
    md_file.write_text("FastAPI 是一个高性能的 Python Web 框架。", encoding="utf-8")
    llm = _ScriptedLLM(responses=["FastAPI 是高性能 Python Web 框架 [1]。"])
    tool = RAGTool(db_path=":memory:", rag_namespace="default", llm=llm)
    try:
        assert "缺少必需参数" in tool.run({})
        assert "不支持的操作" in tool.run({"action": "unknown"})
        assert "file_path" in tool.run({"action": "add_document"})
        assert "非空" in tool.run({"action": "add_text", "text": "  "})
        assert "非空" in tool.run({"action": "search", "query": ""})
        assert "非空" in tool.run({"action": "ask", "question": ""})

        add_doc_res = tool.run({"action": "add_document", "file_path": str(md_file)})
        assert "文档已入库" in add_doc_res
        add_txt_res = tool.run(
            {
                "action": "add_text",
                "namespace": "other",
                "text": "另一命名空间的专属知识：Kubernetes 容器编排。",
            }
        )
        assert "文本已入库" in add_txt_res

        assert "FastAPI" in tool.run({"action": "search", "query": "Web 框架"})
        assert "未找到" in tool.run(
            {"action": "search", "namespace": "default", "query": "Kubernetes"}
        )
        assert "Kubernetes" in tool.run(
            {"action": "search", "namespace": "other", "query": "Kubernetes"}
        )

        ask_res = tool.run({"action": "ask", "question": "FastAPI 是什么？"})
        assert "FastAPI" in ask_res and "参考来源：" in ask_res

        stats_res = tool.run({"action": "stats", "namespace": "default"})
        assert "文档数: 1" in stats_res

        # clear 安全确认保护
        assert "未执行清空" in tool.run({"action": "clear", "namespace": "default"})
        assert "已清空" in tool.run(
            {"action": "clear", "namespace": "default", "confirm": True}
        )
        assert "文档数: 0" in tool.run({"action": "stats", "namespace": "default"})
        assert "文档数: 1" in tool.run({"action": "stats", "namespace": "other"})
    finally:
        tool.close()


def test_simple_agent_combined_memory_and_rag_end_to_end() -> None:
    memory_tool = MemoryTool(user_id="combo_user", db_path=":memory:")
    rag_tool = RAGTool(db_path=":memory:")
    registry = ToolRegistry()
    registry.register_tool(memory_tool)
    registry.register_tool(rag_tool)
    try:
        rag_tool.run(
            {
                "action": "add_text",
                "document_id": "py_path",
                "text": (
                    "Python 学习路径：基础语法 -> 数据结构 -> "
                    "面向对象 -> 项目实践。"
                ),
            }
        )
        llm = _ScriptedLLM(
            responses=[
                (
                    '[TOOL_CALL:memory:{"action": "add", '
                    '"content": "用户王小明已掌握 Python 基础语法", '
                    '"memory_type": "semantic", "importance": 0.9}]'
                ),
                "已记录你的学习进度。",
                (
                    '[TOOL_CALL:memory:{"action": "search", "query": "王小明"}]'
                    '\n[TOOL_CALL:rag:{"action": "search", "query": "Python 学习路径"}]'
                ),
                "根据你的进度，下一步可以学习数据结构与面向对象。",
            ]
        )
        agent = SimpleAgent(name="超级助手", llm=llm, tool_registry=registry)
        assert agent.run("我是王小明，已经学会了基础语法。") == "已记录你的学习进度。"

        agent.clear_history()
        reply = agent.run("下一步我该学什么？")
        assert "数据结构" in reply

        tool_feedback = llm.calls[3][-1]["content"]
        assert "王小明" in tool_feedback
        assert "数据结构" in tool_feedback
    finally:
        memory_tool.close()
        rag_tool.close()


def test_lightweight_import_without_heavy_backends() -> None:
    # 模拟未安装重型后端依赖，确保默认导入链与基础实例化不受影响
    blocked = {"qdrant_client": None, "neo4j": None, "torch": None}
    with patch.dict(sys.modules, blocked):
        from hello_agents.memory import MemoryManager, RAGPipeline
        from hello_agents.tools import MemoryTool, RAGTool

        mgr = MemoryManager(db_path=":memory:")
        pipe = RAGPipeline(db_path=":memory:")
        try:
            assert mgr.get_memory_stats()["total_memories"] == 0
            assert pipe.get_stats()["chunks_count"] == 0
            assert MemoryTool.__name__ == "MemoryTool"
            assert RAGTool.__name__ == "RAGTool"
        finally:
            mgr.close()
            pipe.close()
