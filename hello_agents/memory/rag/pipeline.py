"""RAG 检索增强生成流水线"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from ...core.llm import HelloAgentsLLM
from ..embedding import EmbeddingModel, HashEmbedding, cosine_similarity
from ..storage.document_store import SQLiteDocumentStore
from .document import Document, DocumentProcessor, load_document

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


class SearchHit(BaseModel):
    """RAG 检索命中结果模型。

    实现原理：
        使用 Pydantic v2 统一封装命中文本块、来源及分项得分（综合得分、
        向量余弦得分与轻量文本匹配得分），便于上层格式化与引用输出。
    """

    chunk_id: str
    doc_id: str
    chunk_index: int
    content: str
    score: float
    vector_score: float
    text_score: float
    source: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _tokenize(text: str) -> Set[str]:
    """提取英文/数字词以及中文单字与二元词片用于轻量匹配。"""
    lowered = text.lower()
    tokens: Set[str] = set(_WORD_RE.findall(lowered))
    for seq in _CJK_RE.findall(lowered):
        tokens.update(seq)
        if len(seq) >= 2:
            tokens.update(seq[i : i + 2] for i in range(len(seq) - 1))
    return tokens


def _text_similarity(query: str, content: str) -> float:
    """计算查询与文本块的轻量相似度（范围 0.0 ~ 1.0）。"""
    q = query.lower().strip()
    c = content.lower().strip()
    if not q:
        return 1.0
    if not c:
        return 0.0
    if q in c:
        return min(1.0, 0.7 + 0.3 * len(q) / max(len(c), len(q)))

    q_tokens = _tokenize(q)
    if not q_tokens:
        return 0.0
    c_tokens = _tokenize(c)
    return 0.65 * (len(q_tokens & c_tokens) / len(q_tokens))


class RAGPipeline:
    """轻量本地 RAG 流水线（SQLite 存储 + 混合检索 + LLM 增强问答）。

    实现原理：
        串联「文档加载 -> 滑动窗口切块 -> 向量化（默认零依赖 HashEmbedding）
        -> SQLite 按 namespace 入库 -> 向量余弦 + 文本匹配混合召回 -> 构造
        带引用编号的上下文调用 HelloAgentsLLM 生成回答」全链路。
        LLM 仅在 ask() 且命中结果非空时懒初始化，保证入库与检索零 API 依赖。
    """

    def __init__(
        self,
        namespace: str = "default",
        db_path: str = "./knowledge_base/rag.db",
        store: Optional[SQLiteDocumentStore] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        llm: Optional[HelloAgentsLLM] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
    ) -> None:
        """初始化 RAG 流水线。

        实现原理：
            若外部传入共享 store 则不接管其关闭生命周期（_owns_store=False），
            否则按 db_path 自建 SQLiteDocumentStore；默认使用 HashEmbedding()。
        """
        self.namespace = namespace
        self._owns_store = store is None
        self.store = store or SQLiteDocumentStore(db_path=db_path)
        self.embedding_model: EmbeddingModel = embedding_model or HashEmbedding()
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        """批量编码文本列表并统一为 List[List[float]]。"""
        if not texts:
            return []
        raw = self.embedding_model.encode(texts)
        if not raw:
            return [[] for _ in texts]
        if isinstance(raw[0], list):
            return [[float(x) for x in vec] for vec in raw]
        return [[float(x) for x in raw]]

    def _index_document(
        self,
        document: Document,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """切块、向量化并将单个 Document 幂等写入当前命名空间。"""
        processor = DocumentProcessor(
            chunk_size=chunk_size if chunk_size is not None else self.chunk_size,
            chunk_overlap=(
                chunk_overlap if chunk_overlap is not None else self.chunk_overlap
            ),
        )
        chunks = processor.process_document(document)
        vectors = self._encode_batch([c.content for c in chunks])

        chunk_records: List[Dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            chunk_records.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "embedding": vector,
                    "metadata": chunk.metadata,
                }
            )

        self.store.upsert_document(
            doc_id=document.doc_id,
            namespace=self.namespace,
            source=document.source,
            metadata=document.metadata,
        )
        inserted = self.store.replace_document_chunks(
            doc_id=document.doc_id,
            namespace=self.namespace,
            chunks=chunk_records,
        )
        return {
            "doc_id": document.doc_id,
            "namespace": self.namespace,
            "chunks_count": inserted,
        }

    def add_text(
        self,
        text: str,
        doc_id: Optional[str] = None,
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """将纯文本切块并写入当前命名空间知识库。

        实现原理：
            校验文本非空后构造 Document 对象（未指定 doc_id 时基于内容 MD5
            生成），再复用 _index_document() 完成切块、编码与事务入库。
        """
        if not text or not text.strip():
            raise ValueError("待入库文本不能为空")

        doc = Document(
            content=text,
            doc_id=doc_id or "",
            source=source,
            metadata=dict(metadata or {}),
        )
        return self._index_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def add_document(
        self,
        file_path: str,
        doc_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """加载本地文件并切块入库到当前命名空间。

        实现原理：
            委托 load_document() 读取文件（自动支持常见文本与可选 PDF），
            随后调用 _index_document() 完成切块、向量化与持久化。
        """
        doc = load_document(file_path, doc_id=doc_id, metadata=metadata)
        return self._index_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def search(
        self,
        query: str,
        limit: int = 5,
        min_score: float = 0.05,
    ) -> List[SearchHit]:
        """在当前命名空间内执行混合相似度检索。

        实现原理：
            编码查询文本后读取当前 namespace 的全部块，逐块计算余弦相似度
            vec_score（钳制到 [0.0, 1.0]）与轻量文本匹配分 text_score，以
            0.5 * vec_score + 0.5 * text_score 作为综合分；过滤掉文本零命中
            且向量分低于 0.15 或总分低于 min_score 的候选，按综合分降序
            （同分按块序号升序）返回前 limit 条 SearchHit。
        """
        if limit <= 0 or not query or not query.strip():
            return []

        query_vec = self._encode_batch([query])[0]
        rows = self.store.get_chunks(namespace=self.namespace)
        scored: List[Tuple[float, int, SearchHit]] = []

        for row in rows:
            vec_score = max(0.0, cosine_similarity(query_vec, row["embedding"]))
            text_score = _text_similarity(query, row["content"])
            if text_score == 0.0 and vec_score < 0.15:
                continue

            combined = 0.5 * vec_score + 0.5 * text_score
            if combined < min_score:
                continue

            hit = SearchHit(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=combined,
                vector_score=vec_score,
                text_score=text_score,
                source=row["source"] or row["metadata"].get("source"),
                metadata=row["metadata"],
            )
            scored.append((combined, -row["chunk_index"], hit))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [entry[2] for entry in scored[:limit]]

    def ask(
        self,
        question: str,
        limit: int = 5,
        min_score: float = 0.05,
        include_citations: bool = True,
        max_context_chars: int = 2400,
    ) -> Dict[str, Any]:
        """基于检索到的知识片段执行增强问答。

        实现原理：
            先调用 search() 召回相关片段；若无命中则直接返回未找到提示且
            不触发 LLM 调用。否则按 max_context_chars 拼接带 [编号] 的摘录，
            约束模型仅依据摘录作答，并在 include_citations 为 True 且回答
            未含“参考来源”时自动附加引用来源清单。
        """
        hits = self.search(question, limit=limit, min_score=min_score)
        if not hits:
            return {
                "answer": "知识库中未找到与该问题直接相关的信息。",
                "hits": [],
                "citations": [],
            }

        context_parts: List[str] = []
        citations: List[str] = []
        used_chars = 0

        for idx, hit in enumerate(hits, 1):
            label = hit.source or hit.doc_id
            block = f"[{idx}] 来源: {label}\n{hit.content}"
            if context_parts and used_chars + len(block) > max_context_chars:
                break
            context_parts.append(block)
            citations.append(
                f"[{idx}] {label} (chunk={hit.chunk_index}, score={hit.score:.2f})"
            )
            used_chars += len(block)

        context_text = "\n\n".join(context_parts)
        llm = self.llm or HelloAgentsLLM()
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个严谨的知识库问答助手。请仅依据提供的参考片段回答问题，"
                    "并在关键结论后使用 [编号] 标注来源；若参考片段不足以回答，"
                    "请明确说明知识库中未包含相关信息。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"参考片段：\n{context_text}\n\n"
                    f"问题：{question}"
                ),
            },
        ]
        answer = llm.invoke(messages)

        if include_citations and citations and "参考来源" not in answer:
            answer = f"{answer}\n\n参考来源：\n" + "\n".join(citations)

        return {
            "answer": answer,
            "hits": hits,
            "citations": citations,
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取当前命名空间的知识库统计信息。"""
        return self.store.get_stats(namespace=self.namespace)

    def clear(self) -> int:
        """清空当前命名空间的全部文档与文本块。"""
        return self.store.clear_namespace(namespace=self.namespace)

    def close(self) -> None:
        """关闭流水线自建的 SQLite 存储（共享 store 由创建方负责关闭）。"""
        if self._owns_store:
            self.store.close()


def create_rag_pipeline(
    namespace: str = "default",
    db_path: str = "./knowledge_base/rag.db",
    store: Optional[SQLiteDocumentStore] = None,
    embedding_model: Optional[EmbeddingModel] = None,
    llm: Optional[HelloAgentsLLM] = None,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> RAGPipeline:
    """创建 RAGPipeline 实例的工厂函数。"""
    return RAGPipeline(
        namespace=namespace,
        db_path=db_path,
        store=store,
        embedding_model=embedding_model,
        llm=llm,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
