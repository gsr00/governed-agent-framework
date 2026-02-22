"""Application configuration loaded from environment variables."""

from functools import lru_cache
from os import getenv

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime configuration for the FastAPI service."""

    app_name: str = Field(default="Agentic AI Service")
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    audit_log_path: str = Field(default="./audit/audit.jsonl")
    pending_state_dir: str = Field(default="./state/pending")
    completed_state_dir: str = Field(default="./state/completed")
    policy_data_dir: str = Field(default="./data/policies")
    tool_idempotency_path: str = Field(default="./state/tool_gateway/tickets.json")
    framework_config_path: str = Field(default="./framework.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings so app imports stay lightweight and deterministic."""
    return Settings(
        app_name=getenv("APP_NAME", "Agentic AI Service"),
        app_env=getenv("APP_ENV", "development"),
        log_level=getenv("LOG_LEVEL", "INFO"),
        audit_log_path=getenv("AUDIT_LOG_PATH", "./audit/audit.jsonl"),
        pending_state_dir=getenv("PENDING_STATE_DIR", "./state/pending"),
        completed_state_dir=getenv("COMPLETED_STATE_DIR", "./state/completed"),
        policy_data_dir=getenv("POLICY_DATA_DIR", "./data/policies"),
        tool_idempotency_path=getenv("TOOL_IDEMPOTENCY_PATH", "./state/tool_gateway/tickets.json"),
        framework_config_path=getenv("FRAMEWORK_CONFIG_PATH", "./framework.json"),
    )
