"""情景记忆实现"""

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple

from ..base import BaseMemory, MemoryConfig, MemoryItem

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


class EpisodicMemory(BaseMemory):
    """情景记忆实现：基于 SQLite 存储对话历史、事件和特定情境下的记忆片段。

    实现原理：
        以 SQLite 作为单一数据源，将高频过滤字段（session_id、outcome）
        提升为独立列并建立索引，其余上下文保留在 metadata_json 中。
        对外统一使用 MemoryItem 契约，避免内存缓存与磁盘状态不一致。
    """

    def __init__(
        self,
        config: MemoryConfig,
        storage_backend: Any = None,
        db_path: Optional[str] = None,
        vector_store: Optional[Any] = None,
        embedding_model: Any = None,
    ) -> None:
        """初始化情景记忆实例并建立 SQLite 存储。

        实现原理：
            优先使用显式传入的 db_path，否则回退到 config.storage_path 下的
            memory.db；保留可选的 vector_store / embedding_model 扩展钩子
            供后续接入向量检索，并在构造时立即调用 _init_db() 确保表结构就绪。
        """
        super().__init__(config, storage_backend)
        self.db_path = db_path or os.path.join(config.storage_path, "memory.db")
        self.vector_store = vector_store
        self.embedding_model = embedding_model

        # 初始化 sqlite 数据库
        self._init_db()

    def _init_db(self) -> None:
        """初始化 sqlite 数据库。

        实现原理：
            对非 ':memory:' 文件库先自动创建父目录，避免连接失败；开启
            check_same_thread=False 兼容多线程复用，设置 sqlite3.Row 以便
            按列名读取。使用 executescript() 幂等创建 episodic_memories 表
            及 idx_episodic_user_time（加速按用户和时间范围查询）、
            idx_episodic_session（加速按会话回放）两个索引。
        """
        if self.db_path != ":memory:":
            parent_dir = os.path.dirname(self.db_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodic_memories (
                id            TEXT PRIMARY KEY,
                user_id       TEXT NOT NULL,
                session_id    TEXT NOT NULL DEFAULT 'default_session',
                content       TEXT NOT NULL,
                timestamp     REAL NOT NULL,
                importance    REAL NOT NULL DEFAULT 0.5,
                outcome       TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE INDEX IF NOT EXISTS idx_episodic_user_time
                ON episodic_memories (user_id, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_episodic_session
                ON episodic_memories (session_id);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        """关闭 SQLite 数据库连接。

        实现原理：
            调用底层 sqlite3.Connection.close() 释放文件句柄与事务资源。
        """
        self.conn.close()

    def _parse_metadata(self, raw_json: Optional[str]) -> Dict[str, Any]:
        """安全反序列化 metadata JSON 字符串。

        实现原理：
            采用防御式解析，输入为空、JSON 非法或反序列化结果不是 dict 时
            均回退为空字典 {}，避免单条脏数据中断查询流程。
        """
        if not raw_json:
            return {}
        try:
            parsed = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _row_to_memory_item(
        self,
        row: sqlite3.Row,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryItem:
        """将数据库行转换为 MemoryItem 对象。

        实现原理：
            先反序列化 metadata_json，再以独立列 session_id 和非空 outcome
            覆写对齐（保证索引列与元数据视图一致），最后按需合并检索阶段
            生成的运行时附加字段（如 relevance_score、recency_score）。
        """
        metadata = self._parse_metadata(row["metadata_json"])
        metadata["session_id"] = row["session_id"]
        if row["outcome"] is not None:
            metadata["outcome"] = row["outcome"]
        if extra_metadata:
            metadata.update(extra_metadata)

        return MemoryItem(
            id=row["id"],
            content=row["content"],
            memory_type="episodic",
            user_id=row["user_id"],
            timestamp=datetime.fromtimestamp(float(row["timestamp"])),
            importance=float(row["importance"]),
            metadata=metadata,
        )

    def _tokenize(self, text: str) -> Set[str]:
        """提取英文/数字词以及中文单字与二元词片用于轻量匹配。

        实现原理：
            将文本转小写后，用正则抽取英文/数字词（[a-z0-9_]+），并对连续
            中文片段同时切出单字与相邻二元词片（bigram），无需第三方分词库
            即可支持中英文混合的部分词匹配。
        """
        lowered = text.lower()
        tokens: Set[str] = set(_WORD_RE.findall(lowered))
        for seq in _CJK_RE.findall(lowered):
            tokens.update(seq)
            if len(seq) >= 2:
                tokens.update(seq[i : i + 2] for i in range(len(seq) - 1))
        return tokens

    def _text_similarity(self, query: str, content: str) -> float:
        """计算查询与内容的轻量文本相似度（范围 0.0 ~ 1.0）。

        实现原理：
            分三级打分：空查询直接返回 1.0；查询为内容精确子串时返回
            0.7 + 0.3 * 长度覆盖率（上限 1.0）；否则计算查询词元在内容词元
            中的召回重合率并乘以 0.65，确保精确子串优先于零散词重合。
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
        """添加一条情景记忆到数据库

        实现原理：
            若 ID 为空则调用 _generate_id() 补全；浅拷贝 metadata 避免原地
            修改调用方字典；提取 session_id（默认 'default_session'）和
            outcome 提升为 SQL 独立列，同时保留完整 JSON；将 importance 钳制
            在 [0.0, 1.0]，时间戳存为浮点秒以保留亚秒级顺序，最后使用
            INSERT OR REPLACE 实现幂等写入/覆盖。

        Args:
            memory_item: 记忆项对象（metadata 中可包含 session_id、outcome、
                context、participants、tags 等字段）

        Returns:
            写入后的记忆 ID
        """
        if not memory_item.id:
            memory_item.id = self._generate_id()

        metadata = dict(memory_item.metadata)
        session_id = str(metadata.get("session_id") or "default_session")
        metadata["session_id"] = session_id

        outcome_raw = metadata.get("outcome")
        outcome = None if outcome_raw is None else str(outcome_raw)
        importance = max(0.0, min(1.0, float(memory_item.importance)))
        ts_float = memory_item.timestamp.timestamp()
        metadata_json = json.dumps(metadata, ensure_ascii=False, default=str)

        self.conn.execute(
            """
            INSERT OR REPLACE INTO episodic_memories (
                id, user_id, session_id, content,
                timestamp, importance, outcome, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory_item.id,
                memory_item.user_id,
                session_id,
                memory_item.content,
                ts_float,
                importance,
                outcome,
                metadata_json,
            ),
        )
        self.conn.commit()
        return memory_item.id

    def remove(self, memory_id: str) -> bool:
        """按 ID 删除指定情景记忆

        实现原理：
            执行带参数化占位符的主键 DELETE 语句并提交，通过 cursor.rowcount
            是否大于 0 准确判断记录是否存在并被删除。

        Args:
            memory_id: 要删除的记忆 ID

        Returns:
            是否删除成功（记录存在并被删除返回 True，否则返回 False）
        """
        cursor = self.conn.execute(
            "DELETE FROM episodic_memories WHERE id = ?",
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
        """检索相关情景记忆

        实现原理：
            采用三阶段流水线：
            1. 结构化过滤：根据 user_id、session_id、min_importance（兼容
               importance_threshold 别名）和 time_range 动态拼接参数化 WHERE；
            2. 混合打分：recency_score = 1 / (1 + age_days)，
               importance_weight = 0.8 + 0.4 * importance；非空查询按
               (0.8 * text_score + 0.2 * recency_score) * importance_weight
               计分并跳过未命中项，空查询按 recency_score * importance_weight；
            3. 排序截断：按 (综合得分, 时间戳) 降序排列并返回前 limit 条，
               同时在 metadata 中附加 relevance_score 和 recency_score。

        Args:
            query: 查询文本（为空时可按时间近因与重要性返回最近记忆）
            limit: 返回结果数量上限
            **kwargs: 可选过滤条件，如 user_id、session_id、min_importance、
                time_range（(start_dt, end_dt) 元组）

        Returns:
            按相关度与重要性综合得分降序排列的 MemoryItem 列表
        """
        if limit <= 0:
            return []

        user_id: Optional[str] = kwargs.get("user_id")
        session_id: Optional[str] = kwargs.get("session_id")
        min_importance = kwargs.get("min_importance")
        if min_importance is None:
            min_importance = kwargs.get("importance_threshold")
        time_range: Optional[Tuple[datetime, datetime]] = kwargs.get("time_range")

        conditions: List[str] = []
        params: List[Any] = []
        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if session_id is not None:
            conditions.append("session_id = ?")
            params.append(session_id)
        if min_importance is not None:
            conditions.append("importance >= ?")
            params.append(float(min_importance))
        if time_range is not None:
            start_dt, end_dt = time_range
            conditions.append("timestamp >= ? AND timestamp <= ?")
            params.extend([start_dt.timestamp(), end_dt.timestamp()])

        sql = "SELECT * FROM episodic_memories"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)

        rows = self.conn.execute(sql, params).fetchall()
        now_ts = datetime.now().timestamp()
        has_query = bool(query.strip())
        scored: List[Tuple[float, float, MemoryItem]] = []

        for row in rows:
            row_ts = float(row["timestamp"])
            age_days = max(0.0, (now_ts - row_ts) / 86400.0)
            recency_score = 1.0 / (1.0 + age_days)
            importance_weight = 0.8 + 0.4 * float(row["importance"])

            if has_query:
                text_score = self._text_similarity(query, row["content"])
                if text_score <= 0.0:
                    continue
                base_relevance = 0.8 * text_score + 0.2 * recency_score
            else:
                base_relevance = recency_score

            combined = base_relevance * importance_weight
            item = self._row_to_memory_item(
                row,
                extra_metadata={
                    "relevance_score": combined,
                    "recency_score": recency_score,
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
        """部分更新指定情景记忆

        实现原理：
            采用「查询-合并-写回」模式：先按 ID 读取旧记录，不存在则返回
            False；未传入的字段保留原值，importance 钳制在 [0.0, 1.0]；
            metadata 采用浅合并更新，并同步 session_id 与 outcome 独立列
            （当 metadata 显式将 outcome 置为 None 时，同步从 JSON 中移除
            该键，避免读回残留），最后执行参数化 UPDATE 提交。

        Args:
            memory_id: 要更新的记忆 ID
            content: 新内容，为 None 时保持不变
            importance: 新重要性分数（0.0 ~ 1.0），为 None 时保持不变
            metadata: 要合并更新的元数据字典，为 None 时保持不变

        Returns:
            是否更新成功（记录不存在时返回 False）
        """
        row = self.conn.execute(
            "SELECT * FROM episodic_memories WHERE id = ?",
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

        new_session_id = str(merged_metadata.get("session_id") or row["session_id"])
        merged_metadata["session_id"] = new_session_id

        if "outcome" in merged_metadata:
            raw_outcome = merged_metadata["outcome"]
            if raw_outcome is None:
                new_outcome = None
                merged_metadata.pop("outcome", None)
            else:
                new_outcome = str(raw_outcome)
                merged_metadata["outcome"] = new_outcome
        else:
            new_outcome = row["outcome"]

        metadata_json = json.dumps(merged_metadata, ensure_ascii=False, default=str)
        self.conn.execute(
            """
            UPDATE episodic_memories
            SET content = ?, importance = ?, session_id = ?,
                outcome = ?, metadata_json = ?
            WHERE id = ?
            """,
            (
                new_content,
                new_importance,
                new_session_id,
                new_outcome,
                metadata_json,
                memory_id,
            ),
        )
        self.conn.commit()
        return True

    def has_memory(self, memory_id: str) -> bool:
        """检查指定 ID 的情景记忆是否存在

        实现原理：
            使用轻量主键探测查询 SELECT 1 ... WHERE id = ? LIMIT 1，无需
            读取或反序列化整行内容与 metadata_json。

        Args:
            memory_id: 记忆 ID

        Returns:
            存在返回 True，否则返回 False
        """
        row = self.conn.execute(
            "SELECT 1 FROM episodic_memories WHERE id = ? LIMIT 1",
            (memory_id,),
        ).fetchone()
        return row is not None

    def clear(self) -> None:
        """清空当前表中的所有情景记忆。

        实现原理：
            执行无条件 DELETE FROM episodic_memories 并提交，保留表与索引结构。
        """
        self.conn.execute("DELETE FROM episodic_memories")
        self.conn.commit()

    def get_stats(self) -> Dict[str, Any]:
        """获取情景记忆统计信息

        实现原理：
            通过单次 SQL 聚合查询计算 COUNT(*)、COUNT(DISTINCT session_id)、
            COALESCE(AVG(importance), 0.0) 与 MIN/MAX(timestamp)，并将时间跨度
            由秒换算为天数，避免将全表加载到内存统计。

        Returns:
            统计字典，包含 count、sessions_count、avg_importance、
            time_span_days、memory_type、db_path 等字段
        """
        row = self.conn.execute(
            """
            SELECT
                COUNT(*) AS count,
                COUNT(DISTINCT session_id) AS sessions_count,
                COALESCE(AVG(importance), 0.0) AS avg_importance,
                MIN(timestamp) AS min_ts,
                MAX(timestamp) AS max_ts
            FROM episodic_memories
            """
        ).fetchone()

        min_ts = row["min_ts"]
        max_ts = row["max_ts"]
        if min_ts is None or max_ts is None:
            time_span_days = 0.0
        else:
            time_span_days = max(0.0, (float(max_ts) - float(min_ts)) / 86400.0)

        return {
            "count": int(row["count"]),
            "sessions_count": int(row["sessions_count"]),
            "avg_importance": float(row["avg_importance"]),
            "time_span_days": time_span_days,
            "memory_type": "episodic",
            "db_path": self.db_path,
        }

    def get_all(self) -> List[MemoryItem]:
        """获取全部情景记忆（供 MemoryManager.consolidate_memories 等使用）

        实现原理：
            执行全表查询并按 timestamp DESC 排序，逐行调用
            _row_to_memory_item() 还原为 MemoryItem 列表。

        Returns:
            按时间倒序排列的全部 MemoryItem 列表
        """
        rows = self.conn.execute(
            "SELECT * FROM episodic_memories ORDER BY timestamp DESC"
        ).fetchall()
        return [self._row_to_memory_item(row) for row in rows]

    def forget(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> int:
        """按指定策略遗忘（硬删除）情景记忆（供 MemoryManager.forget_memories 使用）

        实现原理：
            直接在 SQLite 层按策略执行硬删除并返回 cursor.rowcount：
            - importance_based：删除 importance 小于 threshold 的记录；
            - time_based：按 max_age_days 计算截止时间戳并删除更早记录；
            - capacity_based：通过子查询按 (importance DESC, timestamp DESC)
              保留前 max_capacity 条并删除其余记录（容量 <= 0 时全删）；
            - 未知策略抛出 ValueError 防止静默误操作。

        Args:
            strategy: 遗忘策略（importance_based / time_based / capacity_based）
            threshold: importance_based 策略下的重要性阈值
            max_age_days: time_based 策略下的最大保留天数

        Returns:
            被删除的记忆条数
        """
        if strategy == "importance_based":
            cursor = self.conn.execute(
                "DELETE FROM episodic_memories WHERE importance < ?",
                (float(threshold),),
            )
        elif strategy == "time_based":
            cutoff = (datetime.now() - timedelta(days=max_age_days)).timestamp()
            cursor = self.conn.execute(
                "DELETE FROM episodic_memories WHERE timestamp < ?",
                (cutoff,),
            )
        elif strategy == "capacity_based":
            keep_limit = max(0, int(self.config.max_capacity))
            if keep_limit == 0:
                cursor = self.conn.execute("DELETE FROM episodic_memories")
            else:
                cursor = self.conn.execute(
                    """
                    DELETE FROM episodic_memories
                    WHERE id NOT IN (
                        SELECT id FROM episodic_memories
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

    def get_session_episodes(self, session_id: str) -> List[MemoryItem]:
        """获取指定会话的全部情景记忆，按时间升序排列。

        实现原理：
            利用 idx_episodic_session 索引按 session_id 过滤，并按
            timestamp ASC 排序，便于按真实发生顺序回放完整对话。
        """
        rows = self.conn.execute(
            """
            SELECT * FROM episodic_memories
            WHERE session_id = ?
            ORDER BY timestamp ASC
            """,
            (session_id,),
        ).fetchall()
        return [self._row_to_memory_item(row) for row in rows]

    def get_timeline(
        self,
        user_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """获取情景记忆的时间线视图，按时间倒序排列。

        实现原理：
            按可选的 user_id 过滤后执行 ORDER BY timestamp DESC LIMIT ?，
            将每条记录格式化为轻量摘要字典（超过 100 字符的内容截断并附加
            '...'，时间戳转为 ISO 8601 字符串）。
        """
        if limit <= 0:
            return []

        if user_id is not None:
            rows = self.conn.execute(
                """
                SELECT * FROM episodic_memories
                WHERE user_id = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM episodic_memories
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        timeline: List[Dict[str, Any]] = []
        for row in rows:
            content = row["content"]
            summary = content[:100] + "..." if len(content) > 100 else content
            ts_iso = datetime.fromtimestamp(float(row["timestamp"])).isoformat()
            timeline.append(
                {
                    "episode_id": row["id"],
                    "timestamp": ts_iso,
                    "content": summary,
                    "session_id": row["session_id"],
                    "importance": float(row["importance"]),
                    "outcome": row["outcome"],
                }
            )
        return timeline
