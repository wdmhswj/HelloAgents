# HelloAgents

轻量级、可扩展的多智能体框架初始骨架，参考 `HelloAgents` 项目结构构建。

## 项目结构

```text
myHelloAgents/
├── .env.example            # 环境变量配置模板
├── .gitignore              # Python / 虚拟环境 / 密钥忽略规则
├── .python-version         # 默认 Python 版本
├── pyproject.toml          # 项目元数据、依赖与工具配置
├── README.md
├── hello_agents/
│   ├── __init__.py         # 包顶层导出
│   ├── version.py          # 版本信息
│   ├── core/               # 核心抽象：Config / Message / LLM / Agent / Exceptions
│   ├── agents/             # Agent 范式实现（当前含 SimpleAgent）
│   ├── tools/              # 工具系统：Tool 基类 / ToolRegistry / builtin 预留
│   └── utils/              # 日志等通用工具
├── examples/
│   └── basic_usage.py      # 基础运行示例
├── tests/                  # pytest 单元测试
└── docs/                   # 文档预留目录
```

## 快速开始

```bash
# 1. 创建并激活虚拟环境（推荐 uv）
uv venv
source .venv/bin/activate

# 2. 安装项目及开发依赖
uv pip install -e ".[dev]"

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 填入 LLM_MODEL_ID / LLM_API_KEY / LLM_BASE_URL

# 4. 运行单元测试
pytest

# 5. 运行示例
python examples/basic_usage.py
```

## 后续扩展方向

可在当前骨架上按需逐步新增：

- `hello_agents/agents/`：`ReActAgent`、`FunctionCallAgent`、`ReflectionAgent`、`PlanAndSolveAgent`
- `hello_agents/tools/builtin/`：`search`、`calculator`、`terminal` 等内置工具
- `hello_agents/memory/`：记忆与 RAG 系统
- `hello_agents/context/`：上下文工程
- `hello_agents/protocols/`：MCP / A2A / ANP 协议支持
- `hello_agents/evaluation/` 与 `hello_agents/rl/`：评估与强化学习模块
