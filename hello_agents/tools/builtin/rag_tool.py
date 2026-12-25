"""RAG 知识检索工具 - 将轻量 RAGPipeline 封装为标准 Tool"""

import os
from typing import Any, Dict, List, Optional

from ...core.llm import HelloAgentsLLM
from ...memory.embedding import EmbeddingModel
from ...memory.rag import RAGPipeline, create_rag_pipeline
from ...memory.storage import SQLiteDocumentStore
from ..base import Tool, ToolParameter


class RAGTool(Tool):
    """RAG 知识检索工具

    实现原理：
        共享单个 SQLiteDocumentStore 实例，按 namespace 缓存对应的
        RAGPipeline；通过 action 参数统一暴露 add_document / add_text /
        search / ask / stats / clear 操作，方便 SimpleAgent 通过 JSON
        工具调用协议按需检索本地知识库。
    """

    def __init__(
        self,
        knowledge_base_path: str = "./knowledge_base",
        db_path: Optional[str] = None,
        rag_namespace: str = "default",
        embedding_model: Optional[EmbeddingModel] = None,
        llm: Optional[HelloAgentsLLM] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> None:
        """初始化 RAG 工具。

        实现原理：
            优先使用显式传入的 db_path（支持 ':memory:'）；否则在
            knowledge_base_path 下使用 rag.db。仅在非内存库模式下按需创建
            knowledge_base_path 目录，避免测试时产生多余空目录。
        """
        super().__init__(
            name="rag",
            description="RAG 知识检索工具 - 支持文档入库、语义搜索与基于知识库的问答",
        )
        self.knowledge_base_path = knowledge_base_path
        resolved_db_path = db_path or os.path.join(knowledge_base_path, "rag.db")
        if resolved_db_path != ":memory:":
            os.makedirs(knowledge_base_path, exist_ok=True)

        self.db_path = resolved_db_path
        self.rag_namespace = rag_namespace
        self.embedding_model = embedding_model
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = SQLiteDocumentStore(db_path=self.db_path)
        self._pipelines: Dict[str, RAGPipeline] = {}

    def _get_pipeline(self, namespace: Optional[str] = None) -> RAGPipeline:
        """获取或懒创建指定命名空间的 RAGPipeline（共享底层 store）。"""
        target_ns = str(namespace or self.rag_namespace)
        if target_ns not in self._pipelines:
            self._pipelines[target_ns] = create_rag_pipeline(
                namespace=target_ns,
                store=self.store,
                embedding_model=self.embedding_model,
                llm=self.llm,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        return self._pipelines[target_ns]

    def get_parameters(self) -> List[ToolParameter]:
        """定义 RAGTool 支持的参数列表。"""
        return [
            ToolParameter(
                name="action",
                type="string",
                description=(
                    "要执行的操作："
                    "add_document(导入文件), add_text(导入文本), "
                    "search(检索片段), ask(知识库问答), stats(统计), clear(清空)"
                ),
                required=True,
            ),
            ToolParameter(
                name="file_path",
                type="string",
                description="待导入的本地文档路径（支持 txt/md/代码/可选 pdf）",
                required=False,
            ),
            ToolParameter(
                name="text",
                type="string",
                description="待导入的纯文本内容（add_text 时使用）",
                required=False,
            ),
            ToolParameter(
                name="document_id",
                type="string",
                description="可选文档 ID（不传则按内容生成确定性 ID）",
                required=False,
            ),
            ToolParameter(
                name="query",
                type="string",
                description="检索关键词或句子（search 时使用）",
                required=False,
            ),
            ToolParameter(
                name="question",
                type="string",
                description="用户问题（ask 时使用）",
                required=False,
            ),
            ToolParameter(
                name="namespace",
                type="string",
                description="知识库命名空间（默认 default，用于多项目隔离）",
                required=False,
                default="default",
            ),
            ToolParameter(
                name="limit",
                type="integer",
                description="返回命中片段数量上限（默认 5）",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="min_score",
                type="number",
                description="最低相似度得分阈值（默认 0.05）",
                required=False,
                default=0.05,
            ),
            ToolParameter(
                name="include_citations",
                type="boolean",
                description="ask 回答是否附加参考来源（默认 true）",
                required=False,
                default=True,
            ),
            ToolParameter(
                name="chunk_size",
                type="integer",
                description="可选自定义分块大小",
                required=False,
            ),
            ToolParameter(
                name="chunk_overlap",
                type="integer",
                description="可选自定义分块重叠字符数",
                required=False,
            ),
            ToolParameter(
                name="confirm",
                type="boolean",
                description="clear 操作的安全确认标志（必须为 true 才会清空）",
                required=False,
                default=False,
            ),
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        """执行 RAG 工具操作。

        实现原理：
            先校验 action 参数，再按操作名分发到对应命名空间的流水线；
            所有参数缺失、文件不存在或操作异常均捕获为可读中文错误文本，
            保证不中断 Agent 工具调用循环。
        """
        if not self.validate_parameters(parameters):
            return "错误：缺少必需参数 action。"

        action = str(parameters.get("action", "")).strip()
        namespace = parameters.get("namespace") or self.rag_namespace
        try:
            if action == "add_document":
                return self._add_document(
                    file_path=parameters.get("file_path"),
                    document_id=parameters.get("document_id"),
                    namespace=namespace,
                    chunk_size=parameters.get("chunk_size"),
                    chunk_overlap=parameters.get("chunk_overlap"),
                )
            if action == "add_text":
                return self._add_text(
                    text=parameters.get("text"),
                    document_id=parameters.get("document_id"),
                    namespace=namespace,
                    chunk_size=parameters.get("chunk_size"),
                    chunk_overlap=parameters.get("chunk_overlap"),
                )
            if action == "search":
                query = parameters.get("query") or parameters.get("question") or ""
                return self._search(
                    query=str(query),
                    namespace=namespace,
                    limit=int(parameters.get("limit", 5)),
                    min_score=float(parameters.get("min_score", 0.05)),
                )
            if action == "ask":
                question = parameters.get("question") or parameters.get("query") or ""
                return self._ask(
                    question=str(question),
                    namespace=namespace,
                    limit=int(parameters.get("limit", 5)),
                    min_score=float(parameters.get("min_score", 0.05)),
                    include_citations=bool(parameters.get("include_citations", True)),
                )
            if action == "stats":
                return self._get_stats(namespace=namespace)
            if action == "clear":
                return self._clear(
                    confirm=bool(parameters.get("confirm", False)),
                    namespace=namespace,
                )
            return f"错误：不支持的操作 '{action}'。"
        except Exception as exc:
            return f"错误：执行 RAG 操作 '{action}' 失败: {exc}"

    def _add_document(
        self,
        file_path: Optional[str],
        document_id: Optional[str],
        namespace: str,
        chunk_size: Optional[int],
        chunk_overlap: Optional[int],
    ) -> str:
        """导入本地文件到指定命名空间。"""
        if not file_path:
            return "错误：add_document 操作需要提供 file_path 参数。"
        pipeline = self._get_pipeline(namespace)
        info = pipeline.add_document(
            file_path=str(file_path),
            doc_id=document_id,
            chunk_size=None if chunk_size is None else int(chunk_size),
            chunk_overlap=None if chunk_overlap is None else int(chunk_overlap),
        )
        return (
            f"文档已入库 (doc_id: {info['doc_id']}, "
            f"namespace: {info['namespace']}, chunks: {info['chunks_count']})"
        )

    def _add_text(
        self,
        text: Optional[str],
        document_id: Optional[str],
        namespace: str,
        chunk_size: Optional[int],
        chunk_overlap: Optional[int],
    ) -> str:
        """导入纯文本到指定命名空间。"""
        if not text or not str(text).strip():
            return "错误：add_text 操作需要提供非空的 text 参数。"
        pipeline = self._get_pipeline(namespace)
        info = pipeline.add_text(
            text=str(text),
            doc_id=document_id,
            chunk_size=None if chunk_size is None else int(chunk_size),
            chunk_overlap=None if chunk_overlap is None else int(chunk_overlap),
        )
        return (
            f"文本已入库 (doc_id: {info['doc_id']}, "
            f"namespace: {info['namespace']}, chunks: {info['chunks_count']})"
        )

    def _search(
        self,
        query: str,
        namespace: str,
        limit: int,
        min_score: float,
    ) -> str:
        """搜索指定命名空间并格式化返回命中片段。"""
        if not query.strip():
            return "错误：search 操作需要提供非空的 query 参数。"
        hits = self._get_pipeline(namespace).search(
            query=query,
            limit=limit,
            min_score=min_score,
        )
        if not hits:
            return f"在命名空间 '{namespace}' 中未找到与 '{query}' 相关的内容。"

        lines = [f"找到 {len(hits)} 条相关片段 (namespace: {namespace}):"]
        for idx, hit in enumerate(hits, 1):
            label = hit.source or hit.doc_id
            lines.append(
                f"{idx}. [{label}#chunk{hit.chunk_index}] "
                f"(score: {hit.score:.2f})\n{hit.content}"
            )
        return "\n".join(lines)

    def _ask(
        self,
        question: str,
        namespace: str,
        limit: int,
        min_score: float,
        include_citations: bool,
    ) -> str:
        """基于指定命名空间知识库进行问答。"""
        if not question.strip():
            return "错误：ask 操作需要提供非空的 question 参数。"
        result = self._get_pipeline(namespace).ask(
            question=question,
            limit=limit,
            min_score=min_score,
            include_citations=include_citations,
        )
        return str(result["answer"])

    def _get_stats(self, namespace: str) -> str:
        """返回指定命名空间的知识库统计信息。"""
        stats = self._get_pipeline(namespace).get_stats()
        return (
            f"知识库统计 (namespace: {stats['namespace']}):\n"
            f"- 文档数: {stats['documents_count']}\n"
            f"- 文本块数: {stats['chunks_count']}\n"
            f"- 存储路径: {stats['db_path']}"
        )

    def _clear(self, confirm: bool, namespace: str) -> str:
        """在确认标志为 True 时清空指定命名空间。"""
        if not confirm:
            return (
                f"未执行清空：请传入 confirm=true 以确认清空命名空间 "
                f"'{namespace}'。"
            )
        deleted_chunks = self._get_pipeline(namespace).clear()
        return f"已清空命名空间 '{namespace}'，共删除 {deleted_chunks} 个文本块。"

    def close(self) -> None:
        """关闭共享的底层 SQLite 文档存储连接。"""
        self.store.close()
