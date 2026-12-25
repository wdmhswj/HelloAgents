"""记忆模块单元测试"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from hello_agents import HelloAgentsLLM, SimpleAgent, ToolRegistry
from hello_agents.memory import (
    EpisodicMemory,
    HashEmbedding,
    MemoryConfig,
    MemoryItem,
    MemoryManager,
    OpenAICompatibleEmbedding,
    SemanticMemory,
    WorkingMemory,
    cosine_similarity,
    create_embedding_model_with_fallback,
    get_dimension,
    refresh_embedder,
)
from hello_agents.tools import MemoryTool


def test_episodic_add_has_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "memory.db"
    cfg = MemoryConfig(storage_path=str(tmp_path))
    mem = EpisodicMemory(cfg, db_path=str(db_file))
    try:
        # 指定 ID 写入并检查存在性
        raw_meta = {"session_id": "s1", "outcome": "ok", "context": {"k": "v"}}
        item = MemoryItem(
            id="e1",
            content="第一次测试记忆",
            memory_type="episodic",
            user_id="u1",
            importance=0.8,
            metadata=raw_meta,
        )
        assert mem.add(item) == "e1"
        assert mem.has_memory("e1") is True
        assert mem.has_memory("missing") is False

        # 空 ID 自动生成，且不原地修改调用方传入的 metadata
        caller_meta = {"context": {"topic": "misc"}}
        auto_item = MemoryItem(
            id="",
            content="自动生成 ID 的记忆",
            memory_type="episodic",
            user_id="u1",
            metadata=caller_meta,
        )
        auto_id = mem.add(auto_item)
        assert auto_id
        assert mem.has_memory(auto_id) is True
        assert "session_id" not in caller_meta
        loaded_auto = mem.get_session_episodes("default_session")
        assert [m.id for m in loaded_auto] == [auto_id]

        # INSERT OR REPLACE 覆盖同 ID 记录
        updated_item = MemoryItem(
            id="e1",
            content="覆盖后的内容",
            memory_type="episodic",
            user_id="u1",
            importance=0.9,
            metadata={"session_id": "s1", "outcome": "replaced"},
        )
        assert mem.add(updated_item) == "e1"
        assert mem.get_stats()["count"] == 2
    finally:
        mem.close()

    # 重新打开文件数据库，验证持久化
    reopened = EpisodicMemory(cfg, db_path=str(db_file))
    try:
        assert reopened.has_memory("e1") is True
        found = reopened.retrieve("覆盖后的内容", user_id="u1")
        assert len(found) == 2
        assert found[0].id == "e1"
        assert found[0].metadata["relevance_score"] > found[1].metadata[
            "relevance_score"
        ]
        assert found[0].metadata["session_id"] == "s1"
        assert found[0].metadata["outcome"] == "replaced"
        assert found[0].importance == 0.9
    finally:
        reopened.close()


def test_episodic_retrieve_scoring_and_filters() -> None:
    mem = EpisodicMemory(MemoryConfig(), db_path=":memory:")
    try:
        now = datetime.now()
        mem.add(
            MemoryItem(
                id="e1",
                content="昨天学习了 Python 异步编程和 asyncio",
                memory_type="episodic",
                user_id="u1",
                timestamp=now - timedelta(days=2),
                importance=0.8,
                metadata={"session_id": "s1"},
            )
        )
        mem.add(
            MemoryItem(
                id="e2",
                content="今天调试了 Agent memory module SQLite bug",
                memory_type="episodic",
                user_id="u1",
                timestamp=now - timedelta(hours=1),
                importance=0.6,
                metadata={"session_id": "s2"},
            )
        )
        mem.add(
            MemoryItem(
                id="e3",
                content="很久以前的其他用户记录",
                memory_type="episodic",
                user_id="u2",
                timestamp=now - timedelta(days=20),
                importance=0.2,
                metadata={"session_id": "s3"},
            )
        )

        # 中文精确子串匹配与评分附加字段
        res_zh = mem.retrieve("异步编程", limit=5, user_id="u1")
        assert [m.id for m in res_zh] == ["e1"]
        assert "relevance_score" in res_zh[0].metadata
        assert "recency_score" in res_zh[0].metadata

        # 中文部分词元匹配
        res_partial_zh = mem.retrieve("学习异步", limit=5, user_id="u1")
        assert [m.id for m in res_partial_zh] == ["e1"]

        # 英文多词匹配
        res_en = mem.retrieve("sqlite asyncio", limit=5, user_id="u1")
        assert {m.id for m in res_en} == {"e1", "e2"}

        # 空查询按近因与重要性排序
        res_empty = mem.retrieve("", limit=2, user_id="u1")
        assert len(res_empty) == 2
        assert res_empty[0].id == "e2"

        # session_id / min_importance / importance_threshold / time_range / limit<=0
        assert [m.id for m in mem.retrieve("", session_id="s3")] == ["e3"]
        assert [m.id for m in mem.retrieve("", min_importance=0.7)] == ["e1"]
        assert [m.id for m in mem.retrieve("", importance_threshold=0.7)] == ["e1"]
        res_tr = mem.retrieve("", time_range=(now - timedelta(days=5), now))
        assert {m.id for m in res_tr} == {"e1", "e2"}
        assert mem.retrieve("python", limit=0) == []
    finally:
        mem.close()


def test_episodic_update_partial_and_metadata_sync() -> None:
    mem = EpisodicMemory(MemoryConfig(), db_path=":memory:")
    try:
        mem.add(
            MemoryItem(
                id="e1",
                content="原始内容",
                memory_type="episodic",
                user_id="u1",
                importance=0.6,
                metadata={
                    "session_id": "s1",
                    "outcome": "ok",
                    "context": {"topic": "python"},
                },
            )
        )

        # 不存在的 ID 返回 False
        assert mem.update("nonexistent", content="x") is False

        # 部分更新内容与 metadata，保留既有字段与 importance
        assert mem.update("e1", content="更新后内容", metadata={"tag": "note"}) is True
        updated = mem.retrieve("更新后内容", limit=1)[0]
        assert updated.importance == 0.6
        assert updated.metadata["session_id"] == "s1"
        assert updated.metadata["outcome"] == "ok"
        assert updated.metadata["context"] == {"topic": "python"}
        assert updated.metadata["tag"] == "note"

        # 钳制 importance 上下界并同步 session_id / 清空 outcome
        assert (
            mem.update(
                "e1",
                importance=1.5,
                metadata={"session_id": "s2", "outcome": None},
            )
            is True
        )
        assert mem.get_session_episodes("s1") == []
        moved = mem.get_session_episodes("s2")
        assert len(moved) == 1
        assert moved[0].importance == 1.0
        assert "outcome" not in moved[0].metadata

        assert mem.update("e1", importance=-0.3) is True
        assert mem.get_session_episodes("s2")[0].importance == 0.0
    finally:
        mem.close()


def test_episodic_session_timeline_all_and_stats() -> None:
    mem = EpisodicMemory(MemoryConfig(), db_path=":memory:")
    try:
        # 空库统计
        empty_stats = mem.get_stats()
        assert empty_stats["count"] == 0
        assert empty_stats["sessions_count"] == 0
        assert empty_stats["avg_importance"] == 0.0
        assert empty_stats["time_span_days"] == 0.0
        assert empty_stats["memory_type"] == "episodic"

        base = datetime.now() - timedelta(days=10)
        mem.add(
            MemoryItem(
                id="e1",
                content="会话1第一条",
                memory_type="episodic",
                user_id="u1",
                timestamp=base,
                importance=0.4,
                metadata={"session_id": "s1", "outcome": "step1"},
            )
        )
        mem.add(
            MemoryItem(
                id="e2",
                content="会话1第二条",
                memory_type="episodic",
                user_id="u1",
                timestamp=base + timedelta(days=2),
                importance=0.6,
                metadata={"session_id": "s1"},
            )
        )
        mem.add(
            MemoryItem(
                id="e3",
                content="A" * 120,
                memory_type="episodic",
                user_id="u2",
                timestamp=base + timedelta(days=10),
                importance=0.8,
                metadata={"session_id": "s2"},
            )
        )

        # 按时间升序回放会话
        s1_items = mem.get_session_episodes("s1")
        assert [m.id for m in s1_items] == ["e1", "e2"]

        # 时间线倒序、截断超 100 字内容、支持 user_id 与 limit<=0
        tl_all = mem.get_timeline(limit=10)
        assert [entry["episode_id"] for entry in tl_all] == ["e3", "e2", "e1"]
        assert tl_all[0]["content"] == "A" * 100 + "..."
        assert tl_all[2]["outcome"] == "step1"

        tl_u1 = mem.get_timeline(user_id="u1", limit=1)
        assert [entry["episode_id"] for entry in tl_u1] == ["e2"]
        assert mem.get_timeline(limit=0) == []

        # get_all 按时间倒序
        assert [m.id for m in mem.get_all()] == ["e3", "e2", "e1"]

        # get_stats 聚合结果
        stats = mem.get_stats()
        assert stats["count"] == 3
        assert stats["sessions_count"] == 2
        assert stats["avg_importance"] == pytest.approx(0.6)
        assert stats["time_span_days"] == pytest.approx(10.0, abs=0.01)
    finally:
        mem.close()


def test_episodic_forget_strategies_and_invalid() -> None:
    cfg = MemoryConfig(max_capacity=2)
    mem = EpisodicMemory(cfg, db_path=":memory:")
    try:
        now = datetime.now()
        mem.add(
            MemoryItem(
                id="low",
                content="低重要性",
                memory_type="episodic",
                user_id="u1",
                timestamp=now,
                importance=0.05,
            )
        )
        mem.add(
            MemoryItem(
                id="old",
                content="过期记忆",
                memory_type="episodic",
                user_id="u1",
                timestamp=now - timedelta(days=45),
                importance=0.5,
            )
        )
        mem.add(
            MemoryItem(
                id="mid",
                content="中等记忆",
                memory_type="episodic",
                user_id="u1",
                timestamp=now - timedelta(days=1),
                importance=0.6,
            )
        )
        mem.add(
            MemoryItem(
                id="high",
                content="重要记忆",
                memory_type="episodic",
                user_id="u1",
                timestamp=now - timedelta(days=2),
                importance=0.9,
            )
        )
        mem.add(
            MemoryItem(
                id="newer_high",
                content="最新重要记忆",
                memory_type="episodic",
                user_id="u1",
                timestamp=now,
                importance=0.9,
            )
        )

        # importance_based
        assert mem.forget(strategy="importance_based", threshold=0.1) == 1
        assert not mem.has_memory("low")

        # time_based
        assert mem.forget(strategy="time_based", max_age_days=30) == 1
        assert not mem.has_memory("old")

        # capacity_based: max_capacity=2，保留 high 与 newer_high
        assert mem.forget(strategy="capacity_based") == 1
        assert not mem.has_memory("mid")
        assert mem.has_memory("high") and mem.has_memory("newer_high")

        # 非法策略抛 ValueError
        with pytest.raises(ValueError, match="不支持的遗忘策略"):
            mem.forget(strategy="invalid_strategy")

        # max_capacity=0 时删除全部
        mem.config.max_capacity = 0
        assert mem.forget(strategy="capacity_based") == 2
        assert mem.get_stats()["count"] == 0
    finally:
        mem.close()


def test_episodic_remove_and_clear() -> None:
    mem = EpisodicMemory(MemoryConfig(), db_path=":memory:")
    try:
        mem.add(
            MemoryItem(
                id="e1",
                content="待删除",
                memory_type="episodic",
                user_id="u1",
            )
        )
        mem.add(
            MemoryItem(
                id="e2",
                content="待清空",
                memory_type="episodic",
                user_id="u1",
            )
        )

        assert mem.remove("e1") is True
        assert mem.remove("e1") is False
        assert mem.remove("missing") is False
        assert mem.has_memory("e1") is False
        assert mem.has_memory("e2") is True

        mem.clear()
        stats = mem.get_stats()
        assert stats["count"] == 0
        assert stats["sessions_count"] == 0
        assert stats["time_span_days"] == 0.0
    finally:
        mem.close()


def test_working_memory_eviction_ttl_update_and_forget() -> None:
    cfg = MemoryConfig(
        working_memory_capacity=2,
        working_memory_tokens=20,
        working_memory_ttl_minutes=10,
        max_capacity=1,
    )
    wm = WorkingMemory(cfg)

    id1 = wm.add(
        MemoryItem(
            id="w1",
            content="低重要性",
            memory_type="working",
            user_id="u1",
            importance=0.2,
        )
    )
    id2 = wm.add(
        MemoryItem(
            id="w2",
            content="我叫李明",
            memory_type="working",
            user_id="u1",
            importance=0.9,
        )
    )
    assert id1 == "w1" and id2 == "w2"

    # 超容量淘汰低重要性的 w1
    wm.add(
        MemoryItem(
            id="w3",
            content="普通记录",
            memory_type="working",
            user_id="u2",
            importance=0.5,
        )
    )
    assert wm.has_memory("w1") is False
    assert wm.has_memory("w2") is True and wm.has_memory("w3") is True

    # update 同步 token 计数，并支持多词/部分中文词元检索
    old_tokens = wm.get_stats()["current_tokens"]
    assert wm.update(
        "w2",
        content="我叫李明，是一名 Python 后端工程师",
        importance=0.95,
    )
    assert wm.get_stats()["current_tokens"] > old_tokens
    assert [m.id for m in wm.retrieve("", user_id="u1", min_importance=0.9)] == ["w2"]
    assert [m.id for m in wm.retrieve("李明 工程师", user_id="u1")] == ["w2"]

    # TTL 过期自动清理
    wm.memories.append(
        MemoryItem(
            id="w_expired",
            content="已过期",
            memory_type="working",
            user_id="u1",
            timestamp=datetime.now() - timedelta(minutes=20),
        )
    )
    assert wm.has_memory("w_expired") is False

    # forget: importance_based / time_based / capacity_based / 非法策略
    # 提高 working_memory_capacity，单独验证 forget() 三种策略
    wm.capacity = 5
    wm.add(
        MemoryItem(
            id="w_low",
            content="极低重要性",
            memory_type="working",
            user_id="u1",
            importance=0.05,
        )
    )
    assert wm.forget(strategy="importance_based", threshold=0.1) == 1
    assert wm.has_memory("w_low") is False

    # 调大 TTL 以便单独验证 time_based 遗忘策略的删除计数
    wm.expiration_minutes = 60 * 24 * 60
    wm.memories.append(
        MemoryItem(
            id="w_old",
            content="很久以前",
            memory_type="working",
            user_id="u1",
            timestamp=datetime.now() - timedelta(days=40),
            importance=0.6,
        )
    )
    assert wm.forget(strategy="time_based", max_age_days=30) == 1
    assert wm.has_memory("w_old") is False

    # 当前有 w2(0.95), w3(0.5)，max_capacity=1 -> 保留 w2
    assert wm.forget(strategy="capacity_based") == 1
    assert wm.has_memory("w2") is True and wm.has_memory("w3") is False

    with pytest.raises(ValueError, match="不支持的遗忘策略"):
        wm.forget(strategy="bad_strategy")


def test_embedding_hash_openai_and_fallback(monkeypatch) -> None:
    # cosine_similarity 边界
    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)

    # HashEmbedding 确定性、单位长度与语义近似度
    embedder = HashEmbedding(dimension=64)
    assert embedder.dimension == 64
    v1 = embedder.encode("Python 异步编程 asyncio")
    v2 = embedder.encode("Python 异步编程 asyncio")
    v3 = embedder.encode("Python 异步编程")
    v_other = embedder.encode("足球比赛和篮球规则")
    assert v1 == v2
    assert sum(x * x for x in v1) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(v1, v3) > cosine_similarity(v1, v_other)
    batch = embedder.encode(["a", "b"])
    assert len(batch) == 2 and len(batch[0]) == 64

    # OpenAICompatibleEmbedding 缺少配置报错
    monkeypatch.delenv("EMBED_API_KEY", raising=False)
    monkeypatch.delenv("EMBED_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="EMBED_API_KEY"):
        OpenAICompatibleEmbedding(api_key=None, base_url="https://example.com/v1")
    with pytest.raises(ValueError, match="EMBED_BASE_URL"):
        OpenAICompatibleEmbedding(api_key="key", base_url=None)

    # Mock HTTP 请求并验证不附带 x-opencode-session
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "data": [{"embedding": [0.1, 0.2, 0.3]}, {"embedding": [0.4, 0.5, 0.6]}]
    }
    with patch("requests.post", return_value=mock_resp) as mock_post:
        remote = OpenAICompatibleEmbedding(
            model_name="text-embedding-v3",
            api_key="secret",
            base_url="https://example.com/v1/",
        )
        vecs = remote.encode(["hello", "world"])
        assert vecs == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        assert remote.dimension == 3
        call_kwargs = mock_post.call_args.kwargs
        headers = call_kwargs["headers"]
        assert headers["Authorization"] == "Bearer secret"
        assert all(k.lower() != "x-opencode-session" for k in headers)

    # 降级回 HashEmbedding
    fallback = create_embedding_model_with_fallback(
        preferred_type="openai",
        api_key=None,
        base_url=None,
    )
    assert isinstance(fallback, HashEmbedding)

    monkeypatch.setenv("EMBED_MODEL_TYPE", "hash")
    assert isinstance(refresh_embedder(), HashEmbedding)
    assert get_dimension() == 128


def test_semantic_memory_crud_hybrid_and_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "semantic.db"
    cfg = MemoryConfig(storage_path=str(tmp_path), max_capacity=1)
    sm = SemanticMemory(cfg, db_path=str(db_file))
    try:
        raw_meta = {"category": "profile", "subject": "user", "source": "chat"}
        sm.add(
            MemoryItem(
                id="s1",
                content="用户李明是一名 Python 开发工程师",
                memory_type="semantic",
                user_id="u1",
                importance=0.9,
                metadata=raw_meta,
            )
        )
        sm.add(
            MemoryItem(
                id="s2",
                content="深度学习需要掌握反向传播和梯度下降原理",
                memory_type="semantic",
                user_id="u1",
                importance=0.6,
                metadata={"category": "concept", "subject": "ml"},
            )
        )
        sm.add(
            MemoryItem(
                id="s3",
                content="低重要性临时知识",
                memory_type="semantic",
                user_id="u2",
                timestamp=datetime.now() - timedelta(days=40),
                importance=0.05,
            )
        )

        # 混合检索与过滤
        hits = sm.retrieve("李明 Python", limit=5, user_id="u1")
        assert hits and hits[0].id == "s1"
        assert "relevance_score" in hits[0].metadata
        assert "vector_score" in hits[0].metadata
        assert "text_score" in hits[0].metadata

        assert [m.id for m in sm.get_by_category("concept", user_id="u1")] == ["s2"]
        assert [m.id for m in sm.get_by_subject("user", user_id="u1")] == ["s1"]
        assert [m.id for m in sm.retrieve("", category="concept")] == ["s2"]

        # update 内容变更触发重嵌入，且 subject=None 清除独立列与 JSON 键
        assert sm.update(
            "s1",
            content="用户李明精通 FastAPI 与 Python 后端开发",
            metadata={"subject": None, "tag": "backend"},
        )
        assert sm.get_by_subject("user", user_id="u1") == []
        updated = sm.retrieve("FastAPI", user_id="u1")[0]
        assert updated.id == "s1"
        assert "subject" not in updated.metadata
        assert updated.metadata["tag"] == "backend"
        assert sm.update("missing", content="x") is False

        # forget 三种策略
        assert sm.forget(strategy="importance_based", threshold=0.1) == 1
        assert sm.has_memory("s3") is False

        sm.add(
            MemoryItem(
                id="s_old",
                content="旧知识",
                memory_type="semantic",
                user_id="u1",
                timestamp=datetime.now() - timedelta(days=45),
                importance=0.5,
            )
        )
        assert sm.forget(strategy="time_based", max_age_days=30) == 1
        assert sm.forget(strategy="capacity_based") == 1
        assert sm.has_memory("s1") is True

        stats = sm.get_stats()
        assert stats["count"] == 1
        assert stats["memory_type"] == "semantic"
    finally:
        sm.close()

    # 关闭重开持久化校验
    reopened = SemanticMemory(cfg, db_path=str(db_file))
    try:
        assert reopened.has_memory("s1") is True
        assert reopened.retrieve("FastAPI", user_id="u1")[0].id == "s1"
        assert reopened.remove("s1") is True
        reopened.clear()
        assert reopened.get_stats()["count"] == 0
    finally:
        reopened.close()


def test_memory_manager_lifecycle_and_consolidation() -> None:
    with pytest.raises(NotImplementedError):
        MemoryManager(enable_perceptual=True)

    mgr = MemoryManager(user_id="u1", db_path=":memory:")
    try:
        # 自动分类
        id_ep = mgr.add_memory("昨天我和团队讨论了架构方案")
        id_sem = mgr.add_memory("知识图谱的定义和基本原理")
        id_wk = mgr.add_memory("当前待办：补充单元测试", importance=0.95)
        id_low = mgr.add_memory("临时杂项", importance=0.05)

        stats = mgr.get_memory_stats()
        assert stats["total_memories"] == 4
        assert stats["memories_by_type"]["episodic"]["count"] == 1
        assert stats["memories_by_type"]["semantic"]["count"] == 1
        assert stats["memories_by_type"]["working"]["count"] == 2

        # 跨类型检索与过滤
        assert [m.id for m in mgr.retrieve_memories("架构", limit=5)] == [id_ep]
        assert [m.id for m in mgr.retrieve_memories("知识图谱", limit=5)] == [id_sem]
        high = mgr.retrieve_memories("", min_importance=0.9, limit=5)
        assert [m.id for m in high] == [id_wk]

        now = datetime.now()
        tr_hits = mgr.retrieve_memories(
            "临时",
            time_range=(now - timedelta(minutes=5), now + timedelta(minutes=5)),
        )
        assert [m.id for m in tr_hits] == [id_low]

        # 更新与删除
        assert mgr.update_memory(id_wk, content="重要待办：完成里程碑 3 测试") is True
        assert mgr.update_memory("missing", content="x") is False

        # consolidate_memories: importance=0.95 * 1.1 应钳制到 1.0，不触发校验错误
        moved = mgr.consolidate_memories(
            from_type="working",
            to_type="episodic",
            importance_threshold=0.7,
        )
        assert moved == 1
        ep_items = mgr.retrieve_memories("里程碑 3", memory_types=["episodic"])
        assert len(ep_items) == 1
        assert ep_items[0].importance == 1.0

        # forget_memories 清理低重要性记忆
        assert mgr.forget_memories(strategy="importance_based", threshold=0.1) == 1
        assert mgr.remove_memory(id_sem) is True
        assert mgr.remove_memory("missing") is False

        mgr.clear_all_memories()
        assert mgr.get_memory_stats()["total_memories"] == 0
    finally:
        mgr.close()


def test_memory_tool_actions_and_errors() -> None:
    tool = MemoryTool(user_id="u_tool", session_id="ses_t1", db_path=":memory:")
    try:
        assert "缺少必需参数" in tool.run({})
        assert "不支持的操作" in tool.run({"action": "unknown"})
        assert "非空" in tool.run({"action": "add", "content": "  "})

        add_res = tool.run(
            {
                "action": "add",
                "content": "用户喜欢简洁的代码风格",
                "memory_type": "working",
                "importance": 0.9,
            }
        )
        assert "记忆已添加" in add_res
        mem_id = add_res.split("ID: ")[1].split(",")[0].strip()

        search_res = tool.run({"action": "search", "query": "代码风格"})
        assert "用户喜欢简洁的代码风格" in search_res

        assert "记忆系统摘要" in tool.run({"action": "summary"})
        assert "总记忆数: 1" in tool.run({"action": "stats"})

        assert "memory_id" in tool.run({"action": "update", "content": "x"})
        assert "记忆已更新" in tool.run(
            {"action": "update", "memory_id": mem_id, "content": "偏好清晰简洁的代码"}
        )

        assert "共转移 1 条记忆" in tool.run(
            {
                "action": "consolidate",
                "from_type": "working",
                "to_type": "episodic",
                "importance_threshold": 0.7,
            }
        )

        assert "共清理" in tool.run(
            {"action": "forget", "strategy": "importance_based", "threshold": 0.1}
        )

        assert "memory_id" in tool.run({"action": "remove"})
        assert "记忆已删除" in tool.run({"action": "remove", "memory_id": mem_id})
        assert "未找到记忆" in tool.run({"action": "remove", "memory_id": mem_id})

        tool.run({"action": "add", "content": "待清空"})
        assert "已清空" in tool.run({"action": "clear_all"})
        assert "总记忆数: 0" in tool.run({"action": "stats"})

        # 未指定 memory_type 时自动分类（用户档案应进入 semantic）
        auto_res = tool.run(
            {
                "action": "add",
                "content": "用户叫李明，是一名 Python 后端工程师",
            }
        )
        assert "类型: semantic" in auto_res
        miss_res = tool.run({"action": "search", "query": "星座"})
        assert "summary" in miss_res
    finally:
        tool.close()


class _ScriptedLLM(HelloAgentsLLM):
    """按预设序列返回响应并记录所有输入消息"""

    def __init__(self, responses: List[str]) -> None:
        super().__init__(model="scripted", api_key="dummy-key", provider="dummy")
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


def test_simple_agent_with_memory_tool_end_to_end() -> None:
    tool = MemoryTool(user_id="li_ming", db_path=":memory:")
    registry = ToolRegistry()
    registry.register_tool(tool)
    llm = _ScriptedLLM(
        responses=[
            (
                '[TOOL_CALL:memory:{"action": "add", '
                '"content": "用户叫李明，做 Python 开发", '
                '"memory_type": "semantic", "importance": 0.9}]'
            ),
            "好的，我已记住你的信息。",
            '[TOOL_CALL:memory:{"action": "search", "query": "李明 Python"}]',
            "你叫李明，是一名 Python 开发者。",
        ]
    )
    agent = SimpleAgent(name="记忆助手", llm=llm, tool_registry=registry)
    try:
        # 第一轮：保存用户信息
        reply1 = agent.run("你好，我叫李明，做 Python 开发")
        assert reply1 == "好的，我已记住你的信息。"

        # 清空短期对话历史，模拟新会话跨轮回忆
        agent.clear_history()

        # 第二轮：通过 MemoryTool 召回记忆
        reply2 = agent.run("你还记得我是谁吗？")
        assert "李明" in reply2 and "Python" in reply2
        tool_feedback = llm.calls[3][-1]["content"]
        assert "李明" in tool_feedback
        assert "Python" in tool_feedback
    finally:
        tool.close()
