"""RAG 文档加载与切块模块"""

import hashlib
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

_TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".py",
    ".json",
    ".csv",
    ".log",
    ".yaml",
    ".yml",
    ".toml",
}


class Document(BaseModel):
    """RAG 输入文档模型。

    实现原理：
        使用 Pydantic v2 定义文档内容与元数据；未指定 doc_id 时基于内容
        MD5 自动生成确定性 ID，便于重复入库时实现幂等覆盖。
    """

    content: str
    doc_id: str = ""
    source: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """当 doc_id 为空时基于文档内容生成确定性 ID"""
        if not self.doc_id:
            self.doc_id = hashlib.md5(self.content.encode("utf-8")).hexdigest()


class DocumentChunk(BaseModel):
    """切分后的文档块模型。

    实现原理：
        记录所属 doc_id、序号 chunk_index 与块文本；未指定 chunk_id 时由
        doc_id、chunk_index 与前缀内容共同生成 MD5 标识。
    """

    content: str
    doc_id: str
    chunk_index: int = 0
    chunk_id: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """当 chunk_id 为空时生成稳定块 ID"""
        if not self.chunk_id:
            seed = f"{self.doc_id}:{self.chunk_index}:{self.content[:64]}"
            self.chunk_id = hashlib.md5(seed.encode("utf-8")).hexdigest()


def load_document(
    file_path: str,
    doc_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    """从本地文件加载文档内容（支持常见文本格式与可选 PDF）。

    实现原理：
        按扩展名分发读取逻辑：纯文本与代码文件使用 UTF-8 读取（异常字节
        以 replace 容错）；.pdf 采用懒导入 pypdf，缺失时给出清晰安装提示；
        不原地修改调用方传入的 metadata 字典。
    """
    if not file_path or not os.path.isfile(file_path):
        raise FileNotFoundError(f"文档文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext in _TEXT_EXTENSIONS:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    elif ext == ".pdf":
        try:
            import pypdf
        except ImportError as exc:
            raise ImportError(
                "读取 PDF 需要安装 pypdf，请执行: uv pip install -e '.[rag]'"
            ) from exc
        reader = pypdf.PdfReader(file_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        content = "\n\n".join(p.strip() for p in pages if p.strip())
    else:
        raise ValueError(f"暂不支持的文件格式: {ext}")

    merged_metadata = dict(metadata or {})
    merged_metadata.setdefault("source", file_path)
    merged_metadata.setdefault("file_name", os.path.basename(file_path))
    merged_metadata.setdefault("extension", ext)

    return Document(
        content=content,
        doc_id=doc_id or "",
        source=file_path,
        metadata=merged_metadata,
    )


class DocumentProcessor:
    """文档滑动窗口切块处理器。

    实现原理：
        先按段落/换行/句末分隔符切分为语义较完整的片段，再按 chunk_size
        聚合打包并在相邻块之间保留 chunk_overlap 字符重叠以缓解跨块语义
        截断；对于超过 chunk_size 的超长无分隔符片段，使用固定步长
        step = chunk_size - chunk_overlap 强制硬切，确保必然终止。
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None,
    ) -> None:
        """初始化切块器并校验窗口参数合法性。

        实现原理：
            约束 chunk_size > 0 且 0 <= chunk_overlap < chunk_size，保证
            滑动窗口步长始终为正整数。
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")

        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.separators = separators or ["\n\n", "\n", "。", "！", "？", ".", " "]

    def _split_recursive(self, text: str, sep_index: int = 0) -> List[str]:
        """按分隔符优先级递归切分超长文本，末尾退化为定长硬切"""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        if sep_index >= len(self.separators):
            step = self.chunk_size - self.chunk_overlap
            slices: List[str] = []
            for start in range(0, len(cleaned), step):
                part = cleaned[start : start + self.chunk_size].strip()
                if part:
                    slices.append(part)
                if start + self.chunk_size >= len(cleaned):
                    break
            return slices

        sep = self.separators[sep_index]
        if sep not in cleaned:
            return self._split_recursive(cleaned, sep_index + 1)

        segments: List[str] = []
        for raw_part in cleaned.split(sep):
            part = raw_part.strip()
            if not part:
                continue
            if len(part) <= self.chunk_size:
                segments.append(part)
            else:
                segments.extend(self._split_recursive(part, sep_index + 1))
        return segments

    def split_text(self, text: str) -> List[str]:
        """将输入文本切分为带重叠上下文的文本块列表。

        实现原理：
            调用 _split_recursive() 得到基础片段后顺序合并至 chunk_size；
            当新片段放不下时输出当前块，并截取末尾 chunk_overlap 字符作为
            下一块前缀以保留跨块上下文；超长单片段按固定步长直接切分。
        """
        stripped = text.strip()
        if not stripped:
            return []
        if len(stripped) <= self.chunk_size:
            return [stripped]

        segments = self._split_recursive(stripped)
        chunks: List[str] = []
        current = ""

        for seg in segments:
            if not current:
                current = seg
                continue

            candidate = f"{current}\n{seg}"
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            chunks.append(current)
            if self.chunk_overlap > 0:
                tail = current[-self.chunk_overlap :].strip()
                if tail and len(tail) + 1 + len(seg) <= self.chunk_size:
                    current = f"{tail}\n{seg}"
                else:
                    current = seg
            else:
                current = seg

        if current:
            chunks.append(current)

        return chunks

    def process_document(self, document: Document) -> List[DocumentChunk]:
        """将单个 Document 切分为带完整元数据的 DocumentChunk 列表。

        实现原理：
            为每个文本块复制文档元数据并补充 doc_id、chunk_index 与
            total_chunks，避免多个块共享同一字典引用。
        """
        text_chunks = self.split_text(document.content)
        total = len(text_chunks)
        result: List[DocumentChunk] = []

        for idx, chunk_text in enumerate(text_chunks):
            chunk_meta = dict(document.metadata)
            chunk_meta.update(
                {
                    "doc_id": document.doc_id,
                    "chunk_index": idx,
                    "total_chunks": total,
                }
            )
            if document.source is not None:
                chunk_meta.setdefault("source", document.source)

            result.append(
                DocumentChunk(
                    content=chunk_text,
                    doc_id=document.doc_id,
                    chunk_index=idx,
                    metadata=chunk_meta,
                )
            )
        return result

    def process_documents(self, documents: List[Document]) -> List[DocumentChunk]:
        """批量切分多个 Document 对象。

        实现原理：
            依次调用 process_document() 并合并结果列表。
        """
        all_chunks: List[DocumentChunk] = []
        for doc in documents:
            all_chunks.extend(self.process_document(doc))
        return all_chunks
