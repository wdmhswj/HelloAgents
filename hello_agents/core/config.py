"""配置管理"""

import os
from typing import Any, Dict, Optional

from pydantic import BaseModel


class Config(BaseModel):
    """HelloAgents 全局配置"""

    # LLM 配置
    default_model: str = "gpt-4o-mini"
    default_provider: str = "openai"
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    # 系统配置
    debug: bool = False
    log_level: str = "INFO"

    # 对话配置
    max_history_length: int = 100

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载配置"""
        max_tokens_env = os.getenv("MAX_TOKENS")
        return cls(
            default_model=os.getenv("LLM_MODEL_ID", cls.model_fields["default_model"].default),
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(max_tokens_env) if max_tokens_env else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.model_dump()
