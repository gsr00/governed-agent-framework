"""Runtime framework configuration for agents and tool permissions."""

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class FrameworkConfig(BaseModel):
    """Config-driven switches for enabled agents and allowed tools."""

    model_config = ConfigDict(extra="forbid")

    enabled_agents: list[str] = Field(
        default_factory=lambda: ["policy_agent", "risk_agent", "executor_agent"],
    )
    tool_allow_list: list[str] = Field(default_factory=lambda: ["create_ticket"])

    def is_agent_enabled(self, agent_name: str) -> bool:
        return agent_name in set(self.enabled_agents)


def load_framework_config(config_path: str | Path) -> FrameworkConfig:
    """Load framework.json configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        return FrameworkConfig()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return FrameworkConfig.model_validate(payload)
