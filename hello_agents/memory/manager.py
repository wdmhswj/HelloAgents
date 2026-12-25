"""记忆管理器 - 记忆核心层的统一管理接口"""

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMemory, MemoryConfig, MemoryItem
from .types.episodic import EpisodicMemory
from .types.semantic import SemanticMemory
from .types.working import WorkingMemory

logger = logging.getLogger(__name__)


class MemoryManager:
    """记忆管理器 - 统一的记忆操作接口

    实现原理：
        采用门面模式（Facade）统一封装工作记忆、情景记忆与语义记忆，
        屏蔽底层存储差异；对外提供单一的增删改查、跨类型检索、自动分类、
        重要性评估、遗忘清理和短期向长期整合接口。
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        user_id: str = "default_user",
        enable_working: bool = True,
        enable_episodic: bool = True,
        enable_semantic: bool = True,
        enable_perceptual: bool = False,
        db_path: Optional[str] = None,
    ) -> None:
        """初始化记忆管理器并按开关装配各记忆类型。

        实现原理：
            将各已启用记忆实例保存在 self.memory_types 字典中；工作记忆
            驻留内存，情景记忆与语义记忆共享传入的 db_path（或默认
            config.storage_path/memory.db）。感知记忆当前未实现，启用时
            显式抛出 NotImplementedError。
        """
        self.config = config or MemoryConfig()
        self.user_id = user_id
        self.memory_types: Dict[str, BaseMemory] = {}

        if enable_working:
            self.memory_types["working"] = WorkingMemory(self.config)
        if enable_episodic:
            self.memory_types["episodic"] = EpisodicMemory(
                self.config, db_path=db_path
            )
        if enable_semantic:
            self.memory_types["semantic"] = SemanticMemory(
                self.config, db_path=db_path
            )
        if enable_perceptual:
            raise NotImplementedError("PerceptualMemory 尚未实现")

        logger.info(
            "MemoryManager 初始化完成，启用记忆类型: %s",
            list(self.memory_types.keys()),
        )

    def add_memory(
        self,
        content: str,
        memory_type: str = "working",
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        auto_classify: bool = True,
    ) -> str:
        """添加记忆，返回记忆 ID。

        实现原理：
            若开启 auto_classify，先通过关键词/元数据判定记忆类型；若推断
            类型未启用则依次回退到 'working' 或首个已启用类型。若关闭
            auto_classify 且指定类型未启用，则抛出 ValueError。importance
            为 None 时自动计算并钳制到 [0.0, 1.0]，构造 MemoryItem 后委托
            对应记忆类持久化。

        Args:
            content: 记忆内容
            memory_type: 记忆类型（working / episodic / semantic / perceptual）
            importance: 重要性分数 (0.0 ~ 1.0)，为 None 时自动计算
            metadata: 元数据（如 session_id、来源、标签等）
            auto_classify: 是否自动分类到合适的记忆类型
        """
        if not self.memory_types:
            raise ValueError("未启用任何记忆类型")

        target_type = memory_type
        if auto_classify:
            inferred = self._classify_memory_type(content, metadata)
            if inferred in self.memory_types:
                target_type = inferred
            elif "working" in self.memory_types:
                target_type = "working"
            else:
                target_type = next(iter(self.memory_types))
        elif target_type not in self.memory_types:
            raise ValueError(f"不支持或未启用的记忆类型: {target_type}")

        final_importance = (
            self._calculate_importance(content, metadata)
            if importance is None
            else max(0.0, min(1.0, float(importance)))
        )

        memory_item = MemoryItem(
            id=str(uuid.uuid4()),
            content=content,
            memory_type=target_type,
            user_id=self.user_id,
            timestamp=datetime.now(),
            importance=final_importance,
            metadata=dict(metadata) if metadata else {},
        )
        memory_id = self.memory_types[target_type].add(memory_item)
        logger.debug("添加记忆到 %s: %s", target_type, memory_id)
        return memory_id

    def retrieve_memories(
        self,
        query: str,
        memory_types: Optional[List[str]] = None,
        limit: int = 10,
        min_importance: float = 0.0,
        time_range: Optional[Tuple[datetime, datetime]] = None,
        session_id: Optional[str] = None,
    ) -> List[MemoryItem]:
        """跨记忆类型检索相关记忆。

        实现原理：
            将目标类型与已启用类型求交集，逐个调用各记忆类的 retrieve()
            方法并传入统一的过滤参数（user_id、min_importance、可选
            time_range 与 session_id）；汇总结果后按
            (relevance_score, importance, timestamp) 降序排列并截断为 limit。

        Args:
            query: 查询内容
            memory_types: 要检索的记忆类型列表，为 None 时检索全部已启用类型
            limit: 返回数量上限
            min_importance: 最小重要性阈值
            time_range: 可选时间范围 (start_time, end_time)
            session_id: 可选会话 ID 过滤（主要由情景记忆使用）
        """
        if limit <= 0:
            return []

        if memory_types is None:
            target_types = list(self.memory_types.keys())
        else:
            target_types = [t for t in memory_types if t in self.memory_types]

        if not target_types:
            return []

        all_results: List[MemoryItem] = []
        for m_type in target_types:
            memory_instance = self.memory_types[m_type]
            retrieve_kwargs: Dict[str, Any] = {
                "query": query,
                "limit": limit,
                "min_importance": min_importance,
                "user_id": self.user_id,
            }
            if time_range is not None:
                retrieve_kwargs["time_range"] = time_range
            if session_id is not None:
                retrieve_kwargs["session_id"] = session_id

            try:
                type_results = memory_instance.retrieve(**retrieve_kwargs)
                all_results.extend(type_results)
            except Exception as exc:
                logger.warning("检索 %s 记忆时出错: %s", m_type, exc)

        # 按相关度、重要性和时间倒序排序（兼容未提供 relevance_score 的结果）
        all_results.sort(
            key=lambda item: (
                float(item.metadata.get("relevance_score", item.importance)),
                item.importance,
                item.timestamp.timestamp(),
            ),
            reverse=True,
        )
        return all_results[:limit]

    def update_memory(
        self,
        memory_id: str,
        content: Optional[str] = None,
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """更新指定记忆，返回是否成功。

        实现原理：
            遍历所有已启用记忆类型，通过 has_memory() 定位所属实例后委托其
            update() 方法执行部分更新。
        """
        for memory_instance in self.memory_types.values():
            if memory_instance.has_memory(memory_id):
                return memory_instance.update(
                    memory_id,
                    content=content,
                    importance=importance,
                    metadata=metadata,
                )
        logger.warning("未找到记忆: %s", memory_id)
        return False

    def remove_memory(self, memory_id: str) -> bool:
        """删除指定记忆，返回是否成功。

        实现原理：
            遍历所有已启用记忆类型，定位包含 memory_id 的实例后调用 remove()。
        """
        for memory_instance in self.memory_types.values():
            if memory_instance.has_memory(memory_id):
                return memory_instance.remove(memory_id)
        logger.warning("未找到记忆: %s", memory_id)
        return False

    def forget_memories(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> int:
        """执行记忆遗忘清理，返回被清理的记忆条数。

        实现原理：
            依次调用各已启用记忆实例的 forget() 方法并累加删除条数。

        Args:
            strategy: 遗忘策略（importance_based / time_based / capacity_based）
            threshold: 重要性阈值
            max_age_days: 最大保留天数
        """
        total_forgotten = 0
        for memory_instance in self.memory_types.values():
            forget_fn = getattr(memory_instance, "forget", None)
            if callable(forget_fn):
                total_forgotten += int(
                    forget_fn(
                        strategy=strategy,
                        threshold=threshold,
                        max_age_days=max_age_days,
                    )
                )
        logger.info("记忆遗忘完成: %d 条记忆", total_forgotten)
        return total_forgotten

    def consolidate_memories(
        self,
        from_type: str = "working",
        to_type: str = "episodic",
        importance_threshold: float = 0.7,
    ) -> int:
        """记忆整合：将高重要性短期记忆升迁到长期记忆，返回整合条数。

        实现原理：
            从源记忆类型通过 get_all() 读取全部候选记忆，筛选
            importance >= importance_threshold 的条目；为避免 Pydantic v2
            的 le=1.0 校验报错，升迁重要性按 min(1.0, importance * 1.1) 钳制，
            构造目标类型的 MemoryItem 写入目标库后再从源库移除。
        """
        if from_type not in self.memory_types or to_type not in self.memory_types:
            logger.warning("记忆类型不存在或未启用: %s -> %s", from_type, to_type)
            return 0
        if from_type == to_type:
            return 0

        source_memory = self.memory_types[from_type]
        target_memory = self.memory_types[to_type]
        get_all_fn = getattr(source_memory, "get_all", None)
        if not callable(get_all_fn):
            logger.warning("源记忆类型 %s 不支持 get_all()", from_type)
            return 0

        candidates = [
            item
            for item in get_all_fn()
            if item.importance >= importance_threshold
        ]

        consolidated_count = 0
        for item in candidates:
            boosted_importance = min(1.0, item.importance * 1.1)
            promoted = MemoryItem(
                id=item.id,
                content=item.content,
                memory_type=to_type,
                user_id=item.user_id,
                timestamp=item.timestamp,
                importance=boosted_importance,
                metadata=dict(item.metadata),
            )
            target_memory.add(promoted)
            if source_memory.remove(item.id):
                consolidated_count += 1

        logger.info(
            "记忆整合完成: %d 条记忆从 %s 转移到 %s",
            consolidated_count,
            from_type,
            to_type,
        )
        return consolidated_count

    def get_memory_stats(self) -> Dict[str, Any]:
        """获取各类型及汇总的记忆统计信息。

        实现原理：
            遍历所有已启用记忆类型收集各自的 get_stats() 输出，累加活跃
            记录数 count 得到 total_memories，并附上当前关键配置快照。
        """
        stats: Dict[str, Any] = {
            "user_id": self.user_id,
            "enabled_types": list(self.memory_types.keys()),
            "total_memories": 0,
            "memories_by_type": {},
            "config": {
                "max_capacity": self.config.max_capacity,
                "importance_threshold": self.config.importance_threshold,
                "decay_factor": self.config.decay_factor,
            },
        }

        for m_type, memory_instance in self.memory_types.items():
            type_stats = memory_instance.get_stats()
            stats["memories_by_type"][m_type] = type_stats
            stats["total_memories"] += int(type_stats.get("count", 0))

        return stats

    def clear_all_memories(self) -> None:
        """清空全部已启用类型的记忆。

        实现原理：
            逐个调用各记忆实例的 clear() 方法释放全部记忆数据。
        """
        for memory_instance in self.memory_types.values():
            memory_instance.clear()
        logger.info("所有记忆已清空")

    def close(self) -> None:
        """关闭所有持有的底层持久化资源（如 SQLite 连接）。

        实现原理：
            遍历已启用记忆类型，若实例实现了 close() 方法则安全调用。
        """
        for memory_instance in self.memory_types.values():
            close_fn = getattr(memory_instance, "close", None)
            if callable(close_fn):
                close_fn()

    def _classify_memory_type(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]],
    ) -> str:
        """根据内容或元数据自动判断记忆类型。

        实现原理：
            若 metadata 显式指定了 type 则优先采纳；否则依次通过
            _is_episodic_content() 与 _is_semantic_content() 关键词规则
            判定，均未命中时默认归入 'working'。
        """
        if metadata and metadata.get("type"):
            return str(metadata["type"])

        if self._is_episodic_content(content):
            return "episodic"
        if self._is_semantic_content(content):
            return "semantic"
        return "working"

    def _is_episodic_content(self, content: str) -> bool:
        """判断内容是否属于情景记忆。

        实现原理：
            检测文本是否包含典型的时间或事件关键词。
        """
        episodic_keywords = ["昨天", "今天", "明天", "上次", "记得", "发生", "经历"]
        return any(keyword in content for keyword in episodic_keywords)

    def _is_semantic_content(self, content: str) -> bool:
        """判断内容是否属于语义记忆。

        实现原理：
            检测文本是否包含典型的概念、规则、知识或长期用户档案关键词。
        """
        semantic_keywords = [
            "定义",
            "概念",
            "规则",
            "知识",
            "原理",
            "方法",
            "姓名",
            "职业",
            "喜欢",
            "偏好",
            "擅长",
            "工程师",
            "开发者",
            "居住",
        ]
        return any(keyword in content for keyword in semantic_keywords)

    def _calculate_importance(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]],
    ) -> float:
        """计算记忆重要性分数 (0.0 ~ 1.0)。

        实现原理：
            以 0.5 为基础分，按文本长度（>100 加 0.1）、重要性关键词
            （命中加 0.2）和 metadata.priority（high +0.3 / low -0.2）
            综合调整，最后钳制到 [0.0, 1.0]。
        """
        importance = 0.5

        if len(content) > 100:
            importance += 0.1

        important_keywords = ["重要", "关键", "必须", "注意", "警告", "错误"]
        if any(keyword in content for keyword in important_keywords):
            importance += 0.2

        if metadata:
            priority = metadata.get("priority")
            if priority == "high":
                importance += 0.3
            elif priority == "low":
                importance -= 0.2

        return max(0.0, min(1.0, importance))

    def __str__(self) -> str:
        stats = self.get_memory_stats()
        total = stats.get("total_memories", 0)
        return f"MemoryManager(user={self.user_id}, total={total})"
