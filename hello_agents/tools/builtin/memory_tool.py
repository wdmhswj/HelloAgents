"""记忆工具 - 将 MemoryManager 封装为可供 Agent 调用的标准 Tool"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from ...memory import MemoryConfig, MemoryManager
from ..base import Tool, ToolParameter


class MemoryTool(Tool):
    """记忆工具

    实现原理：
        遵循「一切皆为 Tools」的设计原则，通过单一工具入口的 action 参数
        将 add / search / summary / stats / update / remove / forget /
        consolidate / clear_all 路由到 MemoryManager 对应方法，并返回适合
        LLM 阅读与继续推理的中文文本结果。
    """

    def __init__(
        self,
        user_id: str = "default_user",
        memory_config: Optional[MemoryConfig] = None,
        memory_types: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        db_path: Optional[str] = None,
    ) -> None:
        """初始化记忆工具并装配 MemoryManager。

        实现原理：
            根据 memory_types 开关决定启用哪些记忆类型（默认启用 working、
            episodic、semantic）；可选传入 session_id 与 db_path 以支持
            复用 Agent.session_id 和自定义持久化路径。
        """
        super().__init__(
            name="memory",
            description="记忆工具 - 可以存储、检索和管理对话记忆与长期知识",
        )
        self.memory_config = memory_config or MemoryConfig()
        self.memory_types = memory_types or ["working", "episodic", "semantic"]
        self.current_session_id = session_id

        self.memory_manager = MemoryManager(
            config=self.memory_config,
            user_id=user_id,
            enable_working="working" in self.memory_types,
            enable_episodic="episodic" in self.memory_types,
            enable_semantic="semantic" in self.memory_types,
            enable_perceptual="perceptual" in self.memory_types,
            db_path=db_path,
        )

    def get_parameters(self) -> List[ToolParameter]:
        """定义 MemoryTool 支持的参数列表"""
        return [
            ToolParameter(
                name="action",
                type="string",
                description=(
                    "要执行的操作："
                    "add(添加), search(搜索), summary(摘要), stats(统计), "
                    "update(更新), remove(删除), forget(遗忘), "
                    "consolidate(整合), clear_all(清空)"
                ),
                required=True,
            ),
            ToolParameter(
                name="content",
                type="string",
                description="记忆内容（add/update 时使用）",
                required=False,
            ),
            ToolParameter(
                name="query",
                type="string",
                description="搜索查询文本（search 时使用）",
                required=False,
            ),
            ToolParameter(
                name="memory_type",
                type="string",
                description=(
                    "记忆类型：working(短期) / episodic(事件) / "
                    "semantic(长期事实与用户档案)，不传则自动分类"
                ),
                required=False,
                default=None,
            ),
            ToolParameter(
                name="importance",
                type="number",
                description="重要性分数，0.0 ~ 1.0（add/update 时使用）",
                required=False,
            ),
            ToolParameter(
                name="limit",
                type="integer",
                description="返回数量上限（search/summary 时使用）",
                required=False,
                default=5,
            ),
            ToolParameter(
                name="min_importance",
                type="number",
                description="最小重要性阈值（search 时使用）",
                required=False,
                default=0.0,
            ),
            ToolParameter(
                name="memory_id",
                type="string",
                description="目标记忆 ID（update/remove 时必需）",
                required=False,
            ),
            ToolParameter(
                name="strategy",
                type="string",
                description="遗忘策略：importance_based / time_based / capacity_based",
                required=False,
                default="importance_based",
            ),
            ToolParameter(
                name="threshold",
                type="number",
                description="遗忘重要性阈值（forget 时使用）",
                required=False,
                default=0.1,
            ),
            ToolParameter(
                name="max_age_days",
                type="integer",
                description="最大保留天数（forget 的 time_based 策略使用）",
                required=False,
                default=30,
            ),
            ToolParameter(
                name="from_type",
                type="string",
                description="整合来源记忆类型（默认 working）",
                required=False,
                default="working",
            ),
            ToolParameter(
                name="to_type",
                type="string",
                description="整合目标记忆类型（默认 episodic）",
                required=False,
                default="episodic",
            ),
            ToolParameter(
                name="importance_threshold",
                type="number",
                description="整合重要性阈值（默认 0.7）",
                required=False,
                default=0.7,
            ),
        ]

    def run(self, parameters: Dict[str, Any]) -> str:
        """执行记忆工具操作。

        实现原理：
            先通过 validate_parameters() 校验必需参数 action，再按 action
            名称分发到对应私有方法；所有参数缺失或非法情况均返回可读错误
            字符串，避免抛出异常中断 Agent 工具调用循环。
        """
        if not self.validate_parameters(parameters):
            return "错误：缺少必需参数 action。"

        action = str(parameters.get("action", "")).strip()
        if action == "add":
            return self._add_memory(
                content=parameters.get("content", ""),
                memory_type=parameters.get("memory_type"),
                importance=parameters.get("importance"),
            )
        if action == "search":
            return self._search_memory(
                query=parameters.get("query", ""),
                limit=int(parameters.get("limit", 5)),
                memory_type=parameters.get("memory_type"),
                min_importance=float(parameters.get("min_importance", 0.0)),
            )
        if action == "summary":
            return self._get_summary(limit=int(parameters.get("limit", 10)))
        if action == "stats":
            return self._get_stats()
        if action == "update":
            return self._update_memory(
                memory_id=parameters.get("memory_id"),
                content=parameters.get("content"),
                importance=parameters.get("importance"),
            )
        if action == "remove":
            return self._remove_memory(memory_id=parameters.get("memory_id"))
        if action == "forget":
            return self._forget(
                strategy=parameters.get("strategy", "importance_based"),
                threshold=float(parameters.get("threshold", 0.1)),
                max_age_days=int(parameters.get("max_age_days", 30)),
            )
        if action == "consolidate":
            return self._consolidate(
                from_type=parameters.get("from_type", "working"),
                to_type=parameters.get("to_type", "episodic"),
                importance_threshold=float(
                    parameters.get("importance_threshold", 0.7)
                ),
            )
        if action == "clear_all":
            return self._clear_all()
        return f"错误：不支持的操作 '{action}'。"

    def _ensure_session_id(self) -> str:
        """确保存在会话 ID（未显式传入时按时间戳懒生成一次）"""
        if not self.current_session_id:
            self.current_session_id = (
                f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        return self.current_session_id

    def _add_memory(
        self,
        content: str,
        memory_type: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> str:
        """添加一条记忆并附带会话 ID（未指定 memory_type 时自动分类）。"""
        cleaned = str(content).strip() if content is not None else ""
        if not cleaned:
            return "错误：add 操作需要提供非空的 content 参数。"

        metadata = {"session_id": self._ensure_session_id()}
        explicit_type = str(memory_type).strip() if memory_type else ""
        try:
            if explicit_type:
                memory_id = self.memory_manager.add_memory(
                    content=cleaned,
                    memory_type=explicit_type,
                    importance=None if importance is None else float(importance),
                    metadata=metadata,
                    auto_classify=False,
                )
                stored_type = explicit_type
            else:
                memory_id = self.memory_manager.add_memory(
                    content=cleaned,
                    importance=None if importance is None else float(importance),
                    metadata=metadata,
                    auto_classify=True,
                )
                stored_type = next(
                    (
                        m_type
                        for m_type, instance in (
                            self.memory_manager.memory_types.items()
                        )
                        if instance.has_memory(memory_id)
                    ),
                    "working",
                )
            return f"记忆已添加 (ID: {memory_id}, 类型: {stored_type})"
        except Exception as exc:
            return f"错误：添加记忆失败: {exc}"

    def _search_memory(
        self,
        query: str,
        limit: int = 5,
        memory_type: Optional[str] = None,
        min_importance: float = 0.0,
    ) -> str:
        """搜索相关记忆并格式化为可读文本"""
        memory_types = [memory_type] if memory_type else None
        results = self.memory_manager.retrieve_memories(
            query=str(query or ""),
            memory_types=memory_types,
            limit=limit,
            min_importance=min_importance,
        )
        if not results:
            return (
                f"未找到与 '{query}' 相关的记忆。"
                "可尝试更简短的关键词，或调用 action='summary' 查看全部记忆摘要。"
            )

        labels = {
            "working": "工作记忆",
            "episodic": "情景记忆",
            "semantic": "语义记忆",
        }
        lines = [f"找到 {len(results)} 条相关记忆:"]
        for idx, item in enumerate(results, 1):
            label = labels.get(item.memory_type, item.memory_type)
            preview = (
                item.content[:80] + "..."
                if len(item.content) > 80
                else item.content
            )
            lines.append(
                f"{idx}. [{label}] {preview} "
                f"(ID: {item.id}, 重要性: {item.importance:.2f})"
            )
        return "\n".join(lines)

    def _get_summary(self, limit: int = 10) -> str:
        """生成包含统计与重要记忆列表的摘要"""
        stats = self.memory_manager.get_memory_stats()
        lines = [
            "记忆系统摘要:",
            f"- 总记忆数: {stats['total_memories']}",
            f"- 当前会话: {self.current_session_id or '未开始'}",
        ]
        for m_type, type_stats in stats["memories_by_type"].items():
            lines.append(f"- {m_type}: {type_stats.get('count', 0)} 条")

        top_items = self.memory_manager.retrieve_memories(query="", limit=limit)
        if top_items:
            lines.append("重要记忆:")
            for idx, item in enumerate(top_items, 1):
                lines.append(
                    f"{idx}. [{item.memory_type}] {item.content} "
                    f"(重要性: {item.importance:.2f})"
                )
        return "\n".join(lines)

    def _get_stats(self) -> str:
        """格式化返回各类型记忆统计信息"""
        stats = self.memory_manager.get_memory_stats()
        lines = [
            f"用户: {stats['user_id']}",
            f"总记忆数: {stats['total_memories']}",
            f"已启用类型: {', '.join(stats['enabled_types'])}",
        ]
        for m_type, type_stats in stats["memories_by_type"].items():
            lines.append(f"- {m_type}: {type_stats.get('count', 0)} 条")
        return "\n".join(lines)

    def _update_memory(
        self,
        memory_id: Optional[str],
        content: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> str:
        """更新指定 ID 的记忆"""
        if not memory_id:
            return "错误：update 操作需要提供 memory_id 参数。"
        imp_val = None if importance is None else float(importance)
        updated = self.memory_manager.update_memory(
            memory_id=str(memory_id),
            content=content,
            importance=imp_val,
        )
        if updated:
            return f"记忆已更新 (ID: {memory_id})"
        return f"错误：未找到记忆 '{memory_id}'。"

    def _remove_memory(self, memory_id: Optional[str]) -> str:
        """删除指定 ID 的记忆"""
        if not memory_id:
            return "错误：remove 操作需要提供 memory_id 参数。"
        removed = self.memory_manager.remove_memory(str(memory_id))
        if removed:
            return f"记忆已删除 (ID: {memory_id})"
        return f"错误：未找到记忆 '{memory_id}'。"

    def _forget(
        self,
        strategy: str = "importance_based",
        threshold: float = 0.1,
        max_age_days: int = 30,
    ) -> str:
        """按策略执行遗忘清理"""
        try:
            count = self.memory_manager.forget_memories(
                strategy=strategy,
                threshold=threshold,
                max_age_days=max_age_days,
            )
            return f"记忆遗忘完成，共清理 {count} 条记忆 (策略: {strategy})。"
        except Exception as exc:
            return f"错误：遗忘操作失败: {exc}"

    def _consolidate(
        self,
        from_type: str = "working",
        to_type: str = "episodic",
        importance_threshold: float = 0.7,
    ) -> str:
        """将高重要性短期记忆整合到长期记忆"""
        count = self.memory_manager.consolidate_memories(
            from_type=from_type,
            to_type=to_type,
            importance_threshold=importance_threshold,
        )
        return f"记忆整合完成，共转移 {count} 条记忆 ({from_type} -> {to_type})。"

    def _clear_all(self) -> str:
        """清空所有记忆"""
        self.memory_manager.clear_all_memories()
        return "已清空所有记忆。"

    def close(self) -> None:
        """释放记忆管理器持有的底层资源"""
        self.memory_manager.close()
