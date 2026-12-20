"""HelloAgents - 轻量级、可扩展的多智能体框架"""

from .version import __version__, __description__

# 核心组件
from .core import (
    Agent,
    AgentException,
    Config,
    ConfigException,
    HelloAgentsException,
    HelloAgentsLLM,
    LLMException,
    Message,
    ToolException,
)

# Agent 实现
from .agents import SimpleAgent

# 工具系统
from .tools import Tool, ToolParameter, ToolRegistry, global_registry

__all__ = [
    "__version__",
    "__description__",
    # core
    "Agent",
    "Config",
    "HelloAgentsLLM",
    "Message",
    "HelloAgentsException",
    "LLMException",
    "AgentException",
    "ConfigException",
    "ToolException",
    # agents
    "SimpleAgent",
    # tools
    "Tool",
    "ToolParameter",
    "ToolRegistry",
    "global_registry",
]
