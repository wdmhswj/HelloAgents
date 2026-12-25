"""语义记忆实现"""

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from ..base import BaseMemory, MemoryConfig, MemoryItem
from ..embedding import EmbeddingModel, HashEmbedding, cosine_similarity

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


class SemanticMemory(BaseMemory):
    """语义记忆实现：基于 SQLite 与轻量向量混合检索存储稳定事实和知识。

    实现原理：
        以 SQLite 表 semantic_memories 作为单一数据源（可与 episodic_memories
        共用同一个 memory.db），将高频过滤字段 category、subject 提升为独立
        列并建立索引，同时保存嵌入向量 embedding_json 以支持混合相似度检索；
        默认使用零依赖 HashEmbedding，后续可无痛替换为远端或本地模型。
    """

    def __init__(
        self,
        config: MemoryConfig,
        storage_backend: Any = None,
        db_path: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
    ) -> None:
        """初始化语义记忆实例并建立 SQLite 表结构。

        实现原理：
            优先使用显式传入的 db_path，否则回退到 config.storage_path 下的
            memory.db；若未指定 embedding_model 则默认使用 HashEmbedding()，
            构造时立即调用 _init_db() 幂等建表。
        """
        super().__init__(config, storage_backend)
        self.db_path = db_path or os.path.join(config.storage_path, "memory.db")
        self.embedding_model: EmbeddingModel = embedding_model or HashEmbedding()
        self._init_db()

    def _init_db(self) -> None:
        """初始化 semantic_memories 表与索引。

        实现原理：
            对非 ':memory:' 文件库先创建父目录；开启 check_same_thread=False
            与 sqlite3.Row 以便并发复用及按列名取值；使用 executescript()
            幂等创建表及 idx_semantic_user_cat、idx_semantic_subject 索引。
        """
        if self.db_path != ":memory:":
            parent_dir = os.path.dirname(self.db_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS semantic_memories (
                id             TEXT PRIMARY KEY,
                user_id        TEXT NOT NULL,
                category       TEXT NOT NULL DEFAULT 'general',
                subject        TEXT,
                content        TEXT NOT NULL,
                timestamp      REAL NOT NULL,
                importance     REAL NOT NULL DEFAULT 0.5,
                embedding_json TEXT,
                metadata_json  TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_semantic_user_cat
                ON semantic_memories (user_id, category);
            CREATE INDEX IF NOT EXISTS idx_semantic_subject
                ON semantic_memories (subject);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        """关闭 SQLite 数据库连接。

        实现原理：
            调用 sqlite3.Connection.close() 释放文件句柄与事务资源。
        """
        self.conn.close()

    def _parse_metadata(self, raw_json: Optional[str]) -> Dict[str, Any]:
        """安全反序列化 metadata JSON 字符串。

        实现原理：
            输入为空、JSON 非法或非 dict 时均回退为空字典 {}。
        """
        if not raw_json:
            return {}
        try:
            parsed = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _parse_embedding(self, raw_json: Optional[str]) -> List[float]:
        """安全反序列化嵌入向量 JSON 字符串。

        实现原理：
            输入为空、JSON 非法或非列表时回退为空列表，避免检索崩溃。
        """
        if not raw_json:
            return []
        try:
            parsed = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(parsed, list):
            return []
        try:
            return [float(v) for v in parsed]
        except (TypeError, ValueError):
            return []

    def _encode_text(self, text: str) -> List[float]:
        """将文本编码为浮点向量。

        实现原理：
            委托给 self.embedding_model.encode()，返回统一 List[float]。
        """
        vec = self.embedding_model.encode(text)
        return [float(v) for v in vec] if isinstance(vec, list) else []

    def _row_to_memory_item(
        self,
        row: sqlite3.Row,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """将数据库行转换为 MemoryItem 对象。

        实现原理：
            反序列化 metadata_json 后，以独立列 category 和非空 subject
            对齐覆盖，再按需合并检索阶段的评分元数据。
        """
        metadata = self._parse_metadata(row["metadata_json"])
        metadata["category"] = row["category"]
        if row["subject"] is not None:
            metadata["subject"] = row["subject"]
        if extra_metadata:
            metadata.update(extra_metadata)

        return MemoryItem(
            id=row["id"],
            content=row["content"],
            memory_type="semantic",
            user_id=row["user_id"],
            timestamp=datetime.fromtimestamp(float(row["timestamp"])),
            importance=float(row["importance"]),
            metadata=metadata,
        )

    def _tokenize(self, text: str) -> Set[str]:
        """提取英文/数字词以及中文单字与二元词片用于轻量匹配。

        实现原理：
            转小写后抽取 [a-z0-9_]+ 单词及中文连续片段的单字与 bigram，
            无需第三方分词库即可计算中英文混合重合度。
        """
        lowered = text.lower()
        tokens: Set[str] = set(_WORD_RE.findall(lowered))
        for seq in _CJK_RE.findall(lowered):
            tokens.update(seq)
            if len(seq) >= 2:
                tokens.update(seq[i : i + 2] for i in range(len(seq) - 1))
        return tokens

    def _text_similarity(self, query: str, content: str) -> float:
        """计算查询与内容的文本相似度（0.0 ~ 1.0）。

        实现原理：
            空查询返回 1.0；精确子串命中返回 0.7 + 0.3 * 长度覆盖率；
            否则计算查询词元在内容词元中的召回率并乘以 0.65。
        """
        q = query.lower().strip()
        c = content.lower().strip()
        if not q:
            return 1.0
        if not c:
            return 0.0
        if q in c:
            return min(1.0, 0.7 + 0.3 * len(q) / max(len(c), len(q)))

        q_tokens = self._tokenize(q)
        if not q_tokens:
            return 0.0
        c_tokens = self._tokenize(c)
        return 0.65 * (len(q_tokens & c_tokens) / len(q_tokens))

    def add(self, memory_item: MemoryItem) -> str:
        """添加一条语义记忆到数据库。

        实现原理：
            空 ID 时自动生成；浅拷贝 metadata 避免修改调用方字典；提取
            category（默认 'general'）与可选 subject 写入独立列，对内容计算
            嵌入向量存入 embedding_json，钳制 importance 后执行 INSERT OR
            REPLACE 幂等写入。

        Args:
            memory_item: 记忆项对象（metadata 可含 category、subject 等字段）

        Returns:
            写入后的记忆 ID
        """
        if not memory_item.id:
            memory_item.id = self._generate_id()

        metadata = dict(memory_item.metadata)
        category = str(metadata.get("category") or "general")
        metadata["category"] = category

        raw_subject = metadata.get("subject")
        if raw_subject is None:
            subject: Optional[str] = None
            metadata.pop("subject", None)
        else:
            subject = str(raw_subject)
            metadata["subject"] = subject

        importance = max(0.0, min(1.0, float(memory_item.importance)))
        ts_float = memory_item.timestamp.timestamp()
        embedding_json = json.dumps(self._encode_text(memory_item.content))
        metadata_json = json.dumps(metadata, ensure_ascii=False, default=str)

        self.conn.execute(
            """
            INSERT OR REPLACE INTO semantic_memories (
                id, user_id, category, subject, content,
                timestamp, importance, embedding_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_item.id,
                memory_item.user_id,
                category,
                subject,
                memory_item.content,
                ts_float,
                importance,
                embedding_json,
                metadata_json,
            ),
        )
        self.conn.commit()
        return memory_item.id

    def remove(self, memory_id: str) -> bool:
        """按 ID 删除指定语义记忆。

        实现原理：
            执行参数化主键 DELETE，通过 cursor.rowcount > 0 返回是否删除成功。
        """
        cursor = self.conn.execute(
            "DELETE FROM semantic_memories WHERE id = ?",
            (memory_id,),
        )
        self.conn.commit()
        return cursor.rowcount > 0

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        **kwargs: Any,
    ) -> List[MemoryItem]:
        """混合检索相关语义记忆（向量余弦相似度 + 文本匹配 + 重要性加权）。

        实现原理：
            1. SQL 过滤：按 user_id、category、subject、min_importance（兼容
               importance_threshold）和 time_range 参数化拼接 WHERE；
            2. 混合打分：非空查询计算向量余弦相似度 vec_score（钳制在
               [0.0, 1.0]）和文本相似度 text_score，过滤掉两者都极低
               （text_score == 0.0 且 vec_score < 0.15）的无关项，按
               (0.5 * vec_score + 0.5 * text_score) * (0.8 + 0.4 * importance)
               计算综合分；空查询按 importance 与 timestamp 降序返回；
            3. 在返回 metadata 中附加 relevance_score、vector_score、text_score。
        """
        if limit <= 0:
            return []

        user_id: Optional[str] = kwargs.get("user_id")
        category: Optional[str] = kwargs.get("category")
        subject: Optional[str] = kwargs.get("subject")
        min_importance = kwargs.get("min_importance")
        if min_importance is None:
            min_importance = kwargs.get("importance_threshold")
        time_range: Optional[Tuple[datetime, datetime]] = kwargs.get("time_range")

        conditions: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if category is not None:
            conditions.append("category = ?")
            params.append(category)
        if subject is not None:
            conditions.append("subject = ?")
            params.append(subject)
        if min_importance is not None:
            conditions.append("importance >= ?")
            params.append(float(min_importance))
        if time_range is not None:
            start_dt, end_dt = time_range
            conditions.append("timestamp >= ? AND timestamp <= ?")
            params.extend([start_dt.timestamp(), end_dt.timestamp()])

        sql = "SELECT * FROM semantic_memories"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)

        rows = self.conn.execute(sql, params).fetchall()
        has_query = bool(query.strip())
        query_vec = self._encode_text(query) if has_query else []

        scored: List[Tuple[float, float, MemoryItem]] = []
        for row in rows:
            imp = float(row["importance"])
            row_ts = float(row["timestamp"])

            if has_query:
                doc_vec = self._parse_embedding(row["embedding_json"])
                vec_score = max(0.0, cosine_similarity(query_vec, doc_vec))
                text_score = self._text_similarity(query, row["content"])
                if text_score == 0.0 and vec_score < 0.15:
                    continue
                base = 0.5 * vec_score + 0.5 * text_score
                combined = base * (0.8 + 0.4 * imp)
            else:
                vec_score = 0.0
                text_score = 0.0
                combined = imp

            item = self._row_to_memory_item(
                row,
                extra_metadata={
                    "relevance_score": combined,
                    "vector_score": vec_score,
                    "text_score": text_score,
                },
            )
            scored.append((combined, row_ts, item))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [entry[2] for entry in scored[:limit]]

    def update(
        self,
        memory_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """部分更新指定语义记忆，内容变化时自动重新计算嵌入向量。

        实现原理：
            采用「查询-合并-写回」模式：未传入字段保持原值，metadata 浅合并
            并同步 category 与 subject 独立列（显式将 subject 置为 None 时
            同步从 JSON 中移除该键）；仅在 content 变更时重新调用嵌入模型。
        """
        row = self.conn.execute(
            "SELECT * FROM semantic_memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return False

        new_content = row["content"] if content is None else content
        new_importance = (
            float(row["importance"])
            if importance is None
            else max(0.0, min(1.0, float(importance)))
        )

        merged_metadata = self._parse_metadata(row["metadata_json"])
        if metadata is not None:
            merged_metadata.update(metadata)

        new_category = str(merged_metadata.get("category") or row["category"])
        merged_metadata["category"] = new_category

        if "subject" in merged_metadata:
            raw_subject = merged_metadata["subject"]
            if raw_subject is None:
                new_subject: Optional[str] = None
                merged_metadata.pop("subject", None)
            else:
                new_subject = str(raw_subject)
                merged_metadata["subject"] = new_subject
        else:
            new_subject = row["subject"]

        if content is not None:
            embedding_json = json.dumps(self._encode_text(new_content))
        else:
            embedding_json = row["embedding_json"]

        metadata_json = json.dumps(merged_metadata, ensure_ascii=False, default=str)
        self.conn.execute(
            """
            UPDATE semantic_memories
            SET content = ?, importance = ?, category = ?, subject = ?,
                embedding_json = ?, metadata_json = ?
            WHERE id = ?
            """,
            (
                new_content,
                new_importance,
                new_category,
                new_subject,
                embedding_json,
                metadata_json,
                memory_id,
            ),
        )
        self.conn.commit()
        return True

    def has_memory(self, memory_id: str) -> bool:
        """检查指定 ID 的语义记忆是否存在。

        实现原理：
            执行轻量主键探测 SELECT 1 ... WHERE id = ? LIMIT 1。
        """
        row = self.conn.execute(
            "SELECT 1 FROM semantic_memories WHERE id = ? LIMIT 1",
            (memory_id,),
        ).fetchone()
        return row is not None

    def clear(self) -> None:
        """清空全部语义记忆。

        实现原理：
            执行无条件 DELETE FROM semantic_memories，保留表与索引结构。
        """
        self.conn.execute("DELETE FROM semantic_memories")
        self.conn.commit()

    def get_stats(self) -> Dict[str, Any]:
        """获取语义记忆统计信息。

        实现原理：
            通过单次 SQL 聚合查询计算记录总数、分类数与平均重要性。
        """
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS count,
                COUNT(DISTINCT category) AS categories_count,
                COALESCE(AVG(importance), 0.0) AS avg_importance
            FROM semantic_memories
            """
        ).fetchone()

        return {
            "count": int(row["count"]),
            "categories_count": int(row["categories_count"]),
            "avg_importance": float(row["avg_importance"]),
            "memory_type": "semantic",
            "db_path": self.db_path,
        }

    def get_all(self) -> List[MemoryItem]:
        """获取全部语义记忆，按重要性与时间倒序排列。

        实现原理：
            执行全表查询并映射为 MemoryItem 列表，供 MemoryManager 整合使用。
        """
        rows = self.conn.execute(
            """
            SELECT * FROM semantic_memories
            ORDER BY importance DESC, timestamp DESC
            """
        ).fetchall()
        return [self._row_to_memory_item(row) for row in rows]

    def forget(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> int:
        """按指定策略遗忘（硬删除）语义记忆。

        实现原理：
            直接在 SQLite 层执行硬删除并返回 cursor.rowcount：
            - importance_based：删除 importance < threshold 的记录；
            - time_based：删除早于 max_age_days 天前的记录；
            - capacity_based：按 (importance DESC, timestamp DESC) 保留前
              max_capacity 条并删除其余记录（容量 <= 0 时全删）。
        """
        if strategy == "importance_based":
            cursor = self.conn.execute(
                "DELETE FROM semantic_memories WHERE importance < ?",
                (float(threshold),),
            )
        elif strategy == "time_based":
            cutoff = (datetime.now() - timedelta(days=max_age_days)).timestamp()
            cursor = self.conn.execute(
                "DELETE FROM semantic_memories WHERE timestamp < ?",
                (cutoff,),
            )
        elif strategy == "capacity_based":
            keep_limit = max(0, int(self.config.max_capacity))
            if keep_limit == 0:
                cursor = self.conn.execute("DELETE FROM semantic_memories")
            else:
                cursor = self.conn.execute(
                    """
                    DELETE FROM semantic_memories
                    WHERE id NOT IN (
                        SELECT id FROM semantic_memories
                        ORDER BY importance DESC, timestamp DESC
                        LIMIT ?
                    )
                    """,
                    (keep_limit,),
                )
        else:
            raise ValueError(f"不支持的遗忘策略: {strategy}")

        self.conn.commit()
        return cursor.rowcount

    def get_by_category(
        self,
        category: str,
        user_id: Optional[str] = None,
    ) -> List[MemoryItem]:
        """按分类查询语义记忆。

        实现原理：
            利用 idx_semantic_user_cat 索引过滤 category 与可选 user_id，
            按重要性与时间倒序返回。
        """
        if user_id is not None:
            rows = self.conn.execute(
                """
                SELECT * FROM semantic_memories
                WHERE user_id = ? AND category = ?
                ORDER BY importance DESC, timestamp DESC
                """,
                (user_id, category),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM semantic_memories
                WHERE category = ?
                ORDER BY importance DESC, timestamp DESC
                """,
                (category,),
            ).fetchall()
        return [self._row_to_memory_item(row) for row in rows]

    def get_by_subject(
        self,
        subject: str,
        user_id: Optional[str] = None,
    ) -> List[MemoryItem]:
        """按主题查询语义记忆。

        实现原理：
            利用 idx_semantic_subject 索引过滤 subject 与可选 user_id，
            按重要性与时间倒序返回。
        """
        if user_id is not None:
            rows = self.conn.execute(
                """
                SELECT * FROM semantic_memories
                WHERE user_id = ? AND subject = ?
                ORDER BY importance DESC, timestamp DESC
                """,
                (user_id, subject),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM semantic_memories
                WHERE subject = ?
                ORDER BY importance DESC, timestamp DESC
                """,
                (subject,),
            ).fetchall()
        return [self._row_to_memory_item(row) for row in rows]
