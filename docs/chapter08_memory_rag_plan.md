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
| 里程碑 3 | 缺口 3 | `hello_agents/memory/` 记忆核心层、`MemoryTool` 与配置 | ⏳ 待实现 |
| 里程碑 4 | 缺口 4 | `pyproject.toml` 依赖分组、轻量 RAG 流水线、`RAGTool` 与可选后端 | ⏳ 待实现 |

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

## 5. 里程碑 3：搭建 `hello_agents/memory/` 记忆核心层与 `MemoryTool`

### 目标
在不依赖 Qdrant / Neo4j / PyTorch 的前提下，本地完整跑通记忆的数据模型、多类型管理、检索、更新、删除、巩固与遗忘，并封装为 `MemoryTool` 接入 `SimpleAgent`。

### 建议目录结构
```text
hello_agents/
├── memory/
│   ├── __init__.py
│   ├── base.py              # MemoryItem、MemoryConfig、BaseMemory
│   ├── embedding.py         # EmbeddingModel 抽象 + 轻量兜底实现
│   ├── manager.py           # MemoryManager 统一管理入口
│   └── types/
│       ├── __init__.py
│       ├── working.py       # 工作记忆（内存 + 容量上限 + TTL 过期）
│       ├── episodic.py      # 情景记忆（事件记录，可落盘 sqlite3）
│       ├── semantic.py      # 语义记忆（事实/知识本地存储与检索）
│       └── perceptual.py    # 感知记忆（可选，留到最后）
└── tools/
    └── builtin/
        └── memory_tool.py   # 将 MemoryManager 封装为 Tool
```

### 配置补充（`.env.example`）
按需补充嵌入与存储环境变量说明：
- `EMBED_MODEL_TYPE`（如 `tfidf` / `dashscope` / `openai` / `local`）
- `EMBED_MODEL_NAME`
- `EMBED_API_KEY`
- `EMBED_BASE_URL`
- 预留的 `QDRANT_*` / `NEO4J_*` 说明

### 实现要点
1. **`base.py`**：
   - 使用 Pydantic v2 定义 `MemoryItem`（`id`、`content`、`memory_type`、`user_id`、`timestamp`、`importance`、`metadata: Dict[str, Any] = Field(default_factory=dict)`）与 `MemoryConfig`。
   - 定义抽象基类 `BaseMemory`：`add`、`retrieve`、`update`、`remove`、`has_memory`、`clear`、`get_stats`。
2. **`embedding.py`**：
   - 定义统一接口 `EmbeddingModel`（`encode(texts)` 与 `dimension` 属性）。
   - 第一版先提供零重依赖兜底（词频 / hash / TF-IDF），后续在里程碑 4 按需接入 DashScope、OpenAI 兼容 Embedding 或本地 `sentence-transformers`。
   - **注意**：独立实现 HTTP/SDK 调用，不要挂载 `x-opencode-session`。
3. **`types/`**：
   - `WorkingMemory`：短期对话上下文，控制 `working_memory_capacity` 与 `working_memory_ttl_minutes`。
   - `EpisodicMemory`：使用标准库 `sqlite3` 持久化（支持 `:memory:` 便于测试），可在 `metadata` 中记录 `session_id`（复用 `Agent.session_id`）。
   - `SemanticMemory`：先用本地字典/SQLite 存储事实与概念，后续按需接 Neo4j。
4. **`manager.py`**：
   - 统一提供 `add_memory`、`retrieve_memories`、`update_memory`、`remove_memory`、`forget`（按重要性/时间清理）、`consolidate`（将高重要性工作记忆升迁到情景记忆）、`get_memory_stats`。
5. **`tools/builtin/memory_tool.py`**：
   - 继承 `Tool`，`name="memory"`，通过 `action` 参数路由：`add`、`search`、`summary`、`stats`、`update`、`remove`、`forget`、`consolidate`、`clear_all`。

### 验收标准（DoD）
- 新增 `tests/test_memory.py` 覆盖：增删改查、`min_importance` 过滤、`WorkingMemory` TTL/容量淘汰、`consolidate` 升迁、`forget` 清理。
- 配合 `SimpleAgent` + `MemoryTool`（可用 `SequenceLLM` 或真实 LLM）跑通「记录用户姓名/职业 → 后续轮次回忆出用户信息」。
- 全量 `pytest` 与 `ruff check --select E,F` 通过。

---

## 6. 里程碑 4：依赖分组、RAG 流水线与可选后端

### 目标
完善 `pyproject.toml` 可选依赖声明，并按「先轻量本地可跑，再按需升级外部后端」实现多文档检索增强生成（RAG）。

### `pyproject.toml` 可选依赖调整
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

### 建议新增文件
```text
hello_agents/
├── memory/
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── document_store.py    # SQLite 文档块与元数据存储（默认零外部服务）
│   │   ├── qdrant_store.py      # 可选：Qdrant 向量存储（支持内存/本地/云端）
│   │   └── neo4j_store.py       # 可选：Neo4j 图存储
│   └── rag/
│       ├── __init__.py
│       ├── document.py          # 文档加载（.txt/.md/.pdf）与切块
│       └── pipeline.py          # 索引、检索、命名空间隔离与问答编排
└── tools/
    └── builtin/
        └── rag_tool.py          # RAGTool（add_document / search / ask / stats / clear）
examples/
└── chapter08_memory_rag.py      # 记忆助手 / 知识检索助手 / 组合助手示例
tests/
└── test_rag.py                  # RAG 切块、检索、命名空间隔离与降级测试
```

### 分两步推进
1. **Step 4a（轻量本地 RAG）**：
   - 安装 `uv pip install -e ".[rag]"`。
   - 先支持 `.txt` / `.md`（以及可选 `.pdf`）加载与滑动窗口切块。
   - 使用 `scikit-learn` TF-IDF + 余弦相似度 + SQLite `document_store.py` 跑通 `add_document → search → ask`。
   - `ask` 调用现有 `HelloAgentsLLM` 将 Top-K 片段注入提示词生成带出处的回答。
2. **Step 4b（按需升级重后端）**：
   - 接入真语义 Embedding（DashScope / OpenAI 兼容接口 / 本地 `sentence-transformers`）。
   - 按需实现 `qdrant_store.py`、`neo4j_store.py` 及 `markitdown` 多格式解析，缺失依赖时提供清晰的报错或降级提示。

### 验收标准（DoD）
- 对测试 `.md` / `.txt`（及可选 `.pdf`）完成入库、切块、Top-K 检索与 `ask` 问答。
- 验证不同 `rag_namespace` 下的知识库互不串扰。
- **降级回归**：未安装 `qdrant-client` / `neo4j` / `torch` 时，`import hello_agents` 及核心测试依然全部通过。
- 运行 `examples/chapter08_memory_rag.py` 验证「记忆 + RAG 组合助手」端到端流程。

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
