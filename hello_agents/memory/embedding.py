"""统一嵌入模块（轻量兜底 + OpenAI 兼容接口）

说明：
- 定义统一的 EmbeddingModel 抽象与 cosine_similarity 工具函数。
- 提供零重依赖的 HashEmbedding 作为默认兜底实现，无需 numpy/torch/API Key。
- 提供 OpenAICompatibleEmbedding 对接 DashScope / OpenAI 兼容 /embeddings 接口；
  遵循 OpenCode Go 规范，不挂载 x-opencode-session 请求头。
"""

import hashlib
import math
import os
import re
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """计算两个向量的余弦相似度。

    实现原理：
        若任一向量为空、长度不一致或模长为 0，直接返回 0.0；
        否则按 dot(a, b) / (||a|| * ||b||) 计算并钳制在 [-1.0, 1.0]。
    """
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0

    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    score = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return max(-1.0, min(1.0, score))


class EmbeddingModel(ABC):
    """嵌入模型抽象基类。

    实现原理：
        统一约束所有嵌入后端提供 encode()（支持单文本或文本列表）
        与 dimension 属性，便于上层记忆与 RAG 模块无感知切换实现。
    """

    @abstractmethod
    def encode(
        self,
        texts: Union[str, List[str]],
    ) -> Union[List[float], List[List[float]]]:
        """将单条或多条文本编码为浮点向量"""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """返回向量维度"""


class HashEmbedding(EmbeddingModel):
    """基于特征哈希的轻量文本嵌入实现（零重依赖兜底）。

    实现原理：
        抽取英文/数字词以及中文单字与二元词片（bigram），使用确定性
        MD5 哈希映射到固定维度桶并按符号累加，最后做 L2 归一化得到
        单位向量。相同文本在不同进程中始终生成一致向量。
    """

    def __init__(self, dimension: int = 128) -> None:
        if dimension <= 0:
            raise ValueError("dimension 必须为正整数")
        self._dimension = int(dimension)

    def _tokenize(self, text: str) -> List[str]:
        """抽取英文词与中文单字/二元词片（保留频次以反映权重）"""
        lowered = text.lower()
        tokens: List[str] = _WORD_RE.findall(lowered)
        for seq in _CJK_RE.findall(lowered):
            tokens.extend(seq)
            if len(seq) >= 2:
                tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))
        return tokens

    def _embed_single(self, text: str) -> List[float]:
        """将单段文本映射为 L2 归一化向量"""
        vec = [0.0] * self._dimension
        for token in self._tokenize(text):
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def encode(
        self,
        texts: Union[str, List[str]],
    ) -> Union[List[float], List[List[float]]]:
        """编码单条字符串或字符串列表"""
        if isinstance(texts, str):
            return self._embed_single(texts)
        return [self._embed_single(t) for t in texts]

    @property
    def dimension(self) -> int:
        """返回哈希向量维度"""
        return self._dimension


class OpenAICompatibleEmbedding(EmbeddingModel):
    """OpenAI 兼容 REST /embeddings 接口实现。

    实现原理：
        使用 requests 直接请求 POST {base_url}/embeddings，仅携带
        Authorization 与 Content-Type 请求头（不挂载 x-opencode-session），
        符合 OpenCode Go 对非聊天接口的规范；首次 encode() 时自动探测并
        缓存返回向量维度。
    """

    def __init__(
        self,
        model_name: str = "text-embedding-v3",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30,
        dimension: Optional[int] = None,
    ) -> None:
        resolved_key = api_key or os.getenv("EMBED_API_KEY")
        resolved_url = base_url or os.getenv("EMBED_BASE_URL")
        if not resolved_key:
            raise ValueError("缺少 EMBED_API_KEY，请在参数或环境变量中配置。")
        if not resolved_url:
            raise ValueError("缺少 EMBED_BASE_URL，请在参数或环境变量中配置。")

        self.model_name = model_name
        self.api_key = resolved_key
        self.base_url = resolved_url.rstrip("/")
        self.timeout = timeout
        self._dimension = int(dimension) if dimension is not None else None

    def encode(
        self,
        texts: Union[str, List[str]],
    ) -> Union[List[float], List[List[float]]]:
        """调用远端 /embeddings 接口并返回向量。

        实现原理：
            将单条文本包装为单元素列表统一发起一次批量 HTTP 请求，按响应
            data 列表顺序提取浮点向量；仅发送标准 Bearer 鉴权头，不附加
            x-opencode-session。
        """
        import requests

        single = isinstance(texts, str)
        inputs = [texts] if single else list(texts)
        if not inputs:
            return []

        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model_name, "input": inputs}

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Embedding REST 调用失败: {resp.status_code} {resp.text}"
            )

        data = resp.json()
        items = data.get("data") or []
        if len(items) != len(inputs):
            raise RuntimeError("Embedding 响应条数与输入不匹配")

        vectors: List[List[float]] = [
            [float(x) for x in item["embedding"]] for item in items
        ]
        if vectors and self._dimension is None:
            self._dimension = len(vectors[0])

        return vectors[0] if single else vectors

    @property
    def dimension(self) -> int:
        """返回缓存的向量维度（首次调用 encode() 后自动探测）"""
        if self._dimension is None:
            vec = self.encode("dimension_probe")
            if isinstance(vec, list):
                self._dimension = len(vec)
        return int(self._dimension or 0)


def create_embedding_model(
    model_type: str = "hash",
    **kwargs: Any,
) -> EmbeddingModel:
    """按类型创建嵌入模型实例。

    实现原理：
        根据 model_type 工厂分发到 HashEmbedding 或
        OpenAICompatibleEmbedding，不支持的类型直接抛出 ValueError。
    """
    normalized = model_type.strip().lower()
    if normalized == "hash":
        dim = kwargs.get("dimension")
        return HashEmbedding(dimension=int(dim)) if dim else HashEmbedding()
    if normalized in ("openai", "dashscope"):
        return OpenAICompatibleEmbedding(
            model_name=kwargs.get("model_name", "text-embedding-v3"),
            api_key=kwargs.get("api_key"),
            base_url=kwargs.get("base_url"),
            timeout=int(kwargs.get("timeout", 30)),
            dimension=kwargs.get("dimension"),
        )
    raise ValueError(f"不支持的嵌入模型类型: {model_type}")


def create_embedding_model_with_fallback(
    preferred_type: str = "hash",
    **kwargs: Any,
) -> EmbeddingModel:
    """创建嵌入模型，首选后端不可用时自动降级到 HashEmbedding。

    实现原理：
        将 preferred_type 置于候选列表首位，依次尝试初始化；若因缺少密钥、
        地址或网络配置失败，则回退到零依赖的 HashEmbedding 保证流程可用。
    """
    candidates = [preferred_type.strip().lower()]
    if "hash" not in candidates:
        candidates.append("hash")

    last_error: Optional[Exception] = None
    for candidate in candidates:
        try:
            return create_embedding_model(candidate, **kwargs)
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"所有嵌入模型均不可用: {last_error}")


_lock = threading.RLock()
_embedder: Optional[EmbeddingModel] = None


def _build_embedder() -> EmbeddingModel:
    """根据环境变量构建嵌入实例"""
    preferred = os.getenv("EMBED_MODEL_TYPE", "hash").strip()
    kwargs: Dict[str, Any] = {}
    model_name = os.getenv("EMBED_MODEL_NAME", "").strip()
    api_key = os.getenv("EMBED_API_KEY", "").strip()
    base_url = os.getenv("EMBED_BASE_URL", "").strip()

    if model_name:
        kwargs["model_name"] = model_name
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return create_embedding_model_with_fallback(preferred_type=preferred, **kwargs)


def get_text_embedder() -> EmbeddingModel:
    """获取全局共享的文本嵌入实例（线程安全双检锁单例）。

    实现原理：
        使用模块级 RLock 实现懒初始化单例，避免重复创建模型连接；
        环境变量变更后可调用 refresh_embedder() 强制重建。
    """
    global _embedder
    if _embedder is not None:
        return _embedder
    with _lock:
        if _embedder is None:
            _embedder = _build_embedder()
        return _embedder


def get_dimension(default: int = 128) -> int:
    """获取当前嵌入向量维度，失败时回退到默认值。

    实现原理：
        读取全局单例的 dimension 属性；若探测异常则返回 default，
        保证初始化阶段不因探测失败中断。
    """
    try:
        dim = get_text_embedder().dimension
        return dim if dim > 0 else int(default)
    except Exception:
        return int(default)


def refresh_embedder() -> EmbeddingModel:
    """强制重建全局嵌入实例（用于动态切换环境变量）。

    实现原理：
        在锁保护下重新读取环境变量并替换模块级 _embedder 引用。
    """
    global _embedder
    with _lock:
        _embedder = _build_embedder()
        return _embedder
