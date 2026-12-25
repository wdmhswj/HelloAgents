# 第八章：记忆与检索（Memory & RAG）实现计划

本文档整理了在 `myHelloAgents` 中实现「记忆与检索」功能的目标驱动路线图，方便按里程碑逐步推进、验收与回顾。

## 1. 总体目标与设计原则

- **渐进式落地**：不一次性引入 `torch`、`qdrant-client`、`neo4j` 等重依赖，先用标准库（`sqlite3`）和轻量实现跑通闭环，再按需升级到外部向量库/图数据库。
- **与现有架构一致**：沿用 `Agent`、`SimpleAgent`、`HelloAgentsLLM`、`Tool`、`ToolRegistry` 分层，数据模型统一使用 Pydantic v2。
- **会话与记忆分层**：
  - `user_id`：标识跨会话的长期用户记忆。
  - `session_id`（直接复用 `Agent.session_id`）：标识当前对话的工作/情景上下文。
- **OpenCode Go 兼容性**：`x-opencode-session` 仅用于聊天补全接口；后续实现 Embedding 调用时**不要**复用 `Agent._prepare_llm_kwargs()` 挂载该请求头。

## 2. 进度总览

| 里程碑 | 对应缺口 | 核心内容 | 状态 |
| --- | --- | --- | --- |
| 里程碑 1 | 缺口 2 | `ToolRegistry` 支持结构化多参数字典与参数校验 | ✅ 已完成 |
| 里程碑 2 | 缺口 1 | `SimpleAgent` 接入 JSON 工具调用闭环与容错 | ✅ 已完成 |
| 里程碑 3 | 缺口 3 | `hello_agents/memory/` 记忆核心层、`MemoryTool` 与配置 | ✅ 已完成 |
| 里程碑 4 | 缺口 4 | `pyproject.toml` 依赖分组、轻量 RAG 流水线、`RAGTool` 与可选后端 | ✅ Step 4a 已完成（Step 4b 按需可选） |

---

## 3. 里程碑 1：工具系统支持结构化多参数（已完成）

- **目标**：使 `ToolRegistry` 能安全地向 `MemoryTool` / `RAGTool` 这类多参数工具传递 `dict` 参数，同时兼容原有单字符串函数工具。
- **改动文件**：
  - `hello_agents/tools/registry.py`：`execute_tool(name, params: Union[str, Dict[str, Any]])` 支持 `dict` 参数透传与 `validate_parameters()` 前置校验。
  - `tests/test_tools.py`：新增 `AddTool` 与 `test_tool_registry_multi_parameters`。
- **验收状态**：`pytest tests/test_tools.py`（3 passed）。

---

## 4. 里程碑 2：`SimpleAgent` 接入 JSON 工具调用闭环（已完成）

- **目标**：`SimpleAgent` 能自动注入工具清单，解析模型输出的 JSON 工具调用指令，执行工具并将结果回填给模型直到生成最终回答。
- **工具调用协议**：
  ```text
  [TOOL_CALL:{tool_name}:{json_parameters}]
  ```
  示例：`[TOOL_CALL:memory:{"action": "add", "content": "用户叫李明，做 Python 开发"}]`
- **改动文件**：
  - `hello_agents/agents/simple_agent.py`：
    - `__init__` 新增 `tool_registry`、`enable_tool_calling=True`、`max_tool_iterations=3`。
    - `_build_system_prompt()` 拼接工具说明与 JSON 调用协议，不改写 `self.system_prompt`。
    - `_parse_parameters()` 校验参数为合法 JSON 对象（`dict`）；解析失败时将错误信息回填给模型而不是崩溃。
    - `run()` 通过 `llm_kwargs.setdefault(...)` 保留 `Config` 默认值与单次调用参数，并全程复用同一个 `x-opencode-session`。
  - `tests/test_core.py`：新增 5 项测试（提示词不重复拼接、JSON 工具调用两轮闭环与会话复用、非法 JSON 反馈、最大迭代上限、无注册表忽略工具标记）。
- **验收状态**：`pytest`（16 passed），`ruff check --select E,F` 通过。
- **已知边界**：当前正则 `r"\[TOOL_CALL:([^:]+):([^\]]+)\]"` 遇到 JSON 参数内含 `]`（如数组字段 `["a", "b"]`）时会提前截断；后续若有需要，可升级为括号配对解析或原生 `FunctionCallAgent`。

---

## 5. 里程碑 3：搭建 `hello_agents/memory/` 记忆核心层与 `MemoryTool`（已完成）

### 目标
在不依赖 Qdrant / Neo4j / PyTorch 的前提下，本地完整跑通记忆的数据模型、多类型管理、检索、更新、删除、巩固与遗忘，并封装为 `MemoryTool` 接入 `SimpleAgent`。

### 已落地目录结构
```text
hello_agents/
├── memory/
│   ├── __init__.py          # 统一导出记忆核心、类型与嵌入接口
│   ├── base.py              # MemoryItem、MemoryConfig、BaseMemory（Pydantic v2）
│   ├── embedding.py         # EmbeddingModel、HashEmbedding、OpenAICompatibleEmbedding
│   ├── manager.py           # MemoryManager 统一管理入口
│   └── types/
│       ├── __init__.py      # 导出 Working / Episodic / SemanticMemory
│       ├── working.py       # 工作记忆（内存 + 容量/token + TTL + forget）
│       ├── episodic.py      # 情景记忆（SQLite 单一数据源）
│       ├── semantic.py      # 语义记忆（SQLite + 轻量向量混合检索）
│       └── perceptual.py    # 感知记忆（占位，enable_perceptual=True 抛 NotImplementedError）
└── tools/
    ├── __init__.py          # 导出 MemoryTool
    └── builtin/
        ├── __init__.py      # 导出 MemoryTool
        └── memory_tool.py   # 将 MemoryManager 封装为标准 Tool
```

### 已完成内容
1. **`hello_agents/memory/base.py`**：使用 Pydantic v2 定义 `MemoryItem`、`MemoryConfig`、`BaseMemory`。
2. **`hello_agents/memory/embedding.py`**：
   - 定义 `EmbeddingModel` 抽象基类与 `cosine_similarity()`。
   - 默认零重依赖兜底 `HashEmbedding`（128 维 MD5 特征哈希 + 中英文单字/bigram + L2 归一化）。
   - 提供 `OpenAICompatibleEmbedding`（直接请求 `/embeddings`，**不挂载 `x-opencode-session`**），以及 `create_embedding_model()`、`create_embedding_model_with_fallback()` 和线程安全单例 `get_text_embedder()` / `get_dimension()` / `refresh_embedder()`。
3. **`hello_agents/memory/types/`**：
   - `working.py`：`WorkingMemory` 支持容量与估算 token 双重限制、TTL 自动过期、`update()` 同步计数、`get_all()` 与 `forget()`（3 种策略）。
   - `episodic.py`：`EpisodicMemory` 以 SQLite 表 `episodic_memories` 为单一数据源，支持中英文轻量匹配 + 近因与重要性加权、`get_session_episodes()`、`get_timeline()`、`get_all()`、`forget()` 与 `close()`。
   - `semantic.py`：`SemanticMemory` 以 SQLite 表 `semantic_memories` 为单一数据源（可与情景记忆共用 `memory.db`），支持向量余弦 + 文本混合检索、`get_by_category()`、`get_by_subject()`、内容变更自动重嵌入、`forget()` 与 `close()`。
   - `perceptual.py`：保留为可选扩展（`enable_perceptual=True` 当前显式抛出 `NotImplementedError`）。
4. **`hello_agents/memory/manager.py` 与 `hello_agents/memory/__init__.py`**：
   - `MemoryManager` 统一提供 `add_memory`、`retrieve_memories`（支持 `session_id` / `time_range` / `min_importance`）、`update_memory`、`remove_memory`、`forget_memories`、`consolidate_memories`（升迁重要性按 `min(1.0, importance * 1.1)` 钳制以兼容 Pydantic v2）、`get_memory_stats`、`clear_all_memories`、`close`，以及自动分类与重要性评估辅助方法。
5. **`hello_agents/tools/builtin/memory_tool.py`**：
   - 继承 `Tool`（`name="memory"`），通过 `action` 参数路由：`add` / `search` / `summary` / `stats` / `update` / `remove` / `forget` / `consolidate` / `clear_all`，并已在 `tools/builtin/__init__.py` 与 `tools/__init__.py` 导出。
6. **`.env.example`**：已补充 `EMBED_MODEL_TYPE`、`EMBED_MODEL_NAME`、`EMBED_API_KEY`、`EMBED_BASE_URL` 配置说明。

### 验收状态
- `tests/test_memory.py`（12 项测试）：覆盖 `EpisodicMemory`、`WorkingMemory`（含 `forget`）、`Embedding`（含 `requests.post` Mock 验证不挂载 `x-opencode-session`）、`SemanticMemory`（持久化与混合检索）、`MemoryManager`（含 `consolidate` 钳制与 `enable_perceptual`）、`MemoryTool` 全动作，以及 `SimpleAgent + ToolRegistry + MemoryTool` 端到端「记住 → 清历史 → 召回」流程。
- 全量 `pytest`：**28 passed**。
- 新增/修改文件 `ruff check --select E,F`：**All checks passed!**

---

## 6. 里程碑 4：依赖分组、RAG 流水线与可选后端（Step 4a 已完成）

### 目标
完善 `pyproject.toml` 可选依赖声明，并按「先轻量本地可跑，再按需升级外部后端」实现多文档检索增强生成（RAG）。

### `pyproject.toml` 可选依赖（已更新）
```toml
[project.optional-dependencies]
rag = [
    "numpy>=2.0.0,<3.0.0",
    "scikit-learn>=1.0.0",
    "pypdf>=3.9.0",
]
memory = [
    "qdrant-client>=1.9.0",
    "neo4j>=5.0.0",
]
memory-rag = [
    "hello-agents[memory,rag]",
]
```
> 保持 `torch`、`transformers`、`sentence-transformers`、`markitdown`、`spacy` 为按需手动安装，不要放进默认核心 `dependencies`。

### 已落地文件（Step 4a）
```text
hello_agents/
├── memory/
│   ├── __init__.py                  # 统一导出存储与 RAG 接口
│   ├── storage/
│   │   ├── __init__.py
│   │   └── document_store.py        # SQLiteDocumentStore 双表 + 命名空间隔离 + 事务替换
│   └── rag/
│       ├── __init__.py
│       ├── document.py              # Document / DocumentChunk / load_document / DocumentProcessor
│       └── pipeline.py              # SearchHit / RAGPipeline / create_rag_pipeline
└── tools/
    ├── __init__.py                  # 导出 RAGTool
    └── builtin/
        ├── __init__.py              # 导出 RAGTool
        └── rag_tool.py              # RAGTool（add_document / add_text / search / ask / stats / clear）
examples/
└── chapter08_memory_rag.py          # --offline / --live 演示（独立 ml_demo / combo_demo 命名空间）
tests/
└── test_rag.py                      # 6 项 RAG 单元测试与重依赖降级回归
```

### 在线实测连带优化
1. **`hello_agents/tools/registry.py`**：`get_tools_description()` 输出每个 `Tool` 的参数名、类型、必填/可选、默认值与说明，并修复既有长行提示。
2. **`hello_agents/memory/types/working.py`**：`retrieve()` 升级为轻量中英文词元/子串匹配 + 重要性加权，并支持 `time_range` 与 `limit <= 0`。
3. **`hello_agents/memory/manager.py` 与 `hello_agents/tools/builtin/memory_tool.py`**：`_is_semantic_content()` 扩展用户档案关键词；`MemoryTool` 缺省 `memory_type` 时开启 `auto_classify=True` 并返回实际写入类型，搜索未命中时提示使用简短关键词或 `action='summary'`。
4. **`.gitignore`**：新增忽略运行产物目录 `memory_data/` 与 `knowledge_base/`。

### 分步状态
1. **Step 4a（轻量本地 RAG）**：✅ **已完成**
   - 已实现 `.txt` / `.md` / 代码文件 UTF-8 加载、可选 `pypdf` 懒导入、滑动窗口切块、SQLite `SQLiteDocumentStore`（命名空间隔离 + 事务替换）、`HashEmbedding` + 文本轻量混合检索、`RAGPipeline.ask()`（仅命中非空时懒初始化 `HelloAgentsLLM`）以及 `RAGTool`（`clear` 需 `confirm=true`）。
2. **Step 4b（按需升级重后端）**：⏳ **按需可选**
   - 后续按实际需要接入 `qdrant_store.py`、`neo4j_store.py`、`markitdown` 多格式解析以及 DashScope / 本地 `sentence-transformers` 语义嵌入，缺失依赖时保持优雅降级。

### 验收状态
- `pytest -v tests`：**34 passed**（含 `tests/test_rag.py` 6 项、降级导入测试及 `SimpleAgent + MemoryTool + RAGTool` 端到端测试）。
- `ruff check --select E,F`（本次全部新增/修改文件）：**All checks passed!**
- `python examples/chapter08_memory_rag.py --offline`：**退出码 0**，无残留临时目录。
- `python examples/chapter08_memory_rag.py --live`：**实测通过**，验证 `memory_data/memory.db`（`semantic_memories` 自动落盘与跨轮召回）及 `knowledge_base/rag.db`（`ml_demo` / `combo_demo` 命名空间隔离）。

---

## 7. 建议提交节奏

| 阶段 | 推荐 Commit Message |
| --- | --- |
| 里程碑 1 | `feat(tools): support dict parameters and validation in ToolRegistry` |
| 里程碑 2 | `feat(agents): integrate JSON tool calling into SimpleAgent` |
| 里程碑 3 | `feat(memory): add core memory system and MemoryTool` |
| 里程碑 4 | `feat(rag): add lightweight RAG pipeline and RAGTool` |

## 8. 参考源码位置（`HelloAgents`）

- 记忆核心：`HelloAgents/hello_agents/memory/base.py`、`manager.py`、`embedding.py`、`types/`
- RAG 与存储：`HelloAgents/hello_agents/memory/rag/`、`storage/`
- 内置工具：`HelloAgents/hello_agents/tools/builtin/memory_tool.py`、`rag_tool.py`
- 章节示例：`HelloAgents/examples/chapter08_memory_rag.py`
