"""工作记忆实现

实现功能和特点：
- 容量和时间限制：确保只保留最近和最相关的短期记忆。
- 重要性与时间衰减淘汰：尊重调用方传入的重要性分数。
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from ..base import BaseMemory, MemoryConfig, MemoryItem


class WorkingMemory(BaseMemory):
    """工作记忆实现

    特点：
    - 容量有限（条数与估算 token 双重限制）
    - 时效性强（按 TTL 自动清理过期记忆）
    - 优先级管理（按重要性与时间衰减淘汰）
    """

    def __init__(self, config: MemoryConfig, storage_backend: Any = None) -> None:
        super().__init__(config, storage_backend)
        self.capacity = config.working_memory_capacity
        self.max_tokens = config.working_memory_tokens
        self.expiration_minutes = config.working_memory_ttl_minutes

        self.current_token_count = 0
        self.session_start_time = datetime.now()
        self.memories: List[MemoryItem] = []

    def add(self, memory_item: MemoryItem) -> str:
        """添加记忆项，若超过容量或 token 限制则淘汰低优先级记忆"""
        self._clear_expired_memories()

        if not memory_item.id:
            memory_item.id = self._generate_id()

        self.memories.append(memory_item)
        self.current_token_count += self._estimate_tokens(memory_item.content)

        self._check_capacity()
        return memory_item.id

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        **kwargs: Any,
    ) -> List[MemoryItem]:
        """检索相关记忆，支持 user_id / min_importance 过滤"""
        self._clear_expired_memories()

        min_importance = float(kwargs.get("min_importance", 0.0))
        user_id: Optional[str] = kwargs.get("user_id")
        query_lower = query.lower().strip()

        results: List[MemoryItem] = []
        for item in self.memories:
            if user_id is not None and item.user_id != user_id:
                continue
            if item.importance < min_importance:
                continue
            if query_lower and query_lower not in item.content.lower():
                continue
            results.append(item)

        results.sort(key=lambda x: (-x.importance, -x.timestamp.timestamp()))
        return results[:limit]

    def update(
        self,
        memory_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """更新指定记忆项，并同步 token 计数"""
        for item in self.memories:
            if item.id == memory_id:
                if content is not None:
                    old_tokens = self._estimate_tokens(item.content)
                    new_tokens = self._estimate_tokens(content)
                    item.content = content
                    self.current_token_count = max(
                        0, self.current_token_count - old_tokens + new_tokens
                    )
                if importance is not None:
                    item.importance = max(0.0, min(1.0, importance))
                if metadata is not None:
                    item.metadata.update(metadata)
                self._check_capacity()
                return True
        return False

    def remove(self, memory_id: str) -> bool:
        """删除指定记忆项并更新 token 计数"""
        for idx, item in enumerate(self.memories):
            if item.id == memory_id:
                del self.memories[idx]
                removed_tokens = self._estimate_tokens(item.content)
                self.current_token_count = max(
                    0, self.current_token_count - removed_tokens
                )
                return True
        return False

    def has_memory(self, memory_id: str) -> bool:
        """检查记忆是否存在"""
        self._clear_expired_memories()
        return any(item.id == memory_id for item in self.memories)

    def clear(self) -> None:
        """清空所有工作记忆"""
        self.memories.clear()
        self.current_token_count = 0

    def get_all(self) -> List[MemoryItem]:
        """获取全部有效工作记忆副本"""
        self._clear_expired_memories()
        return self.memories.copy()

    def forget(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> int:
        """按指定策略遗忘工作记忆，返回删除条数。

        实现原理：
            先清理 TTL 过期项，再根据策略收集待删除 ID 并调用 remove()：
            - importance_based：删除 importance < threshold 的记忆；
            - time_based：删除早于 max_age_days 天前的记忆；
            - capacity_based：超过 config.max_capacity 时，按
              (importance, timestamp) 从低到高删除超出部分；
            - 未知策略抛出 ValueError。
        """
        self._clear_expired_memories()
        now = datetime.now()
        to_remove: List[str] = []

        if strategy == "importance_based":
            to_remove = [m.id for m in self.memories if m.importance < threshold]
        elif strategy == "time_based":
            cutoff = now - timedelta(days=max_age_days)
            to_remove = [m.id for m in self.memories if m.timestamp < cutoff]
        elif strategy == "capacity_based":
            keep_limit = max(0, int(self.config.max_capacity))
            if len(self.memories) > keep_limit:
                ordered = sorted(
                    self.memories,
                    key=lambda m: (m.importance, m.timestamp),
                )
                excess = len(self.memories) - keep_limit
                to_remove = [m.id for m in ordered[:excess]]
        else:
            raise ValueError(f"不支持的遗忘策略: {strategy}")

        removed = 0
        for memory_id in to_remove:
            if self.remove(memory_id):
                removed += 1
        return removed

    def get_stats(self) -> Dict[str, Any]:
        """获取工作记忆统计信息"""
        self._clear_expired_memories()
        return {
            "count": len(self.memories),
            "capacity": self.capacity,
            "current_tokens": self.current_token_count,
            "max_tokens": self.max_tokens,
            "expiration_minutes": self.expiration_minutes,
        }

    def _estimate_tokens(self, text: str) -> int:
        """粗略估算中英文混合文本的 token 数"""
        stripped = text.strip()
        if not stripped:
            return 0
        return max(1, len(stripped) // 2)

    def _eviction_score(
        self,
        memory_item: MemoryItem,
        now: datetime,
    ) -> Tuple[float, datetime]:
        """计算淘汰排序键（越小越先被淘汰）"""
        age_seconds = max(0.0, (now - memory_item.timestamp).total_seconds())
        time_decay = max(0.1, 1.0 - age_seconds / 3600.0)
        return (memory_item.importance * time_decay, memory_item.timestamp)

    def _clear_expired_memories(self) -> None:
        """清理过期的记忆项"""
        now = datetime.now()
        ttl = timedelta(minutes=self.expiration_minutes)
        expired_ids = [
            item.id for item in self.memories if now - item.timestamp > ttl
        ]
        for memory_id in expired_ids:
            self.remove(memory_id)

    def _check_capacity(self) -> None:
        """检查条数与 token 上限，超限时淘汰低优先级记忆"""
        now = datetime.now()
        while len(self.memories) > 1 and (
            len(self.memories) > self.capacity
            or self.current_token_count > self.max_tokens
        ):
            victim = min(
                self.memories,
                key=lambda item: self._eviction_score(item, now),
            )
            self.remove(victim.id)
