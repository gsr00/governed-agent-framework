"""Filesystem-based audit utilities."""

import re
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
LONG_DIGITS_PATTERN = re.compile(r"\b\d{10,}\b")
SK_TOKEN_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}\b")
BEARER_PATTERN = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b")


class EventType(str, Enum):
    """Allowed audit event categories."""

    INTAKE = "INTAKE"
    STATE_TRANSITION = "STATE_TRANSITION"
    AGENT_RESULT = "AGENT_RESULT"
    LLM_CALL = "LLM_CALL"
    LLM_RESULT = "LLM_RESULT"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    FINAL_PACKET = "FINAL_PACKET"
    ERROR = "ERROR"


class Severity(str, Enum):
    """Allowed audit severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


class Actor(str, Enum):
    """Allowed audit actors."""

    API = "api"
    ORCHESTRATOR = "orchestrator"
    POLICY_AGENT = "policy_agent"
    RISK_AGENT = "risk_agent"
    EXECUTOR_AGENT = "executor_agent"
    TOOL_GATEWAY = "tool_gateway"


class Status(str, Enum):
    """Allowed audit statuses."""

    OK = "OK"
    REFUSED = "REFUSED"
    NEEDS_APPROVAL = "NEEDS_APPROVAL"
    EXECUTED = "EXECUTED"
    FAILED = "FAILED"


def utc_iso8601_z() -> str:
    """Return UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def redact_text(value: str) -> str:
    """Redact sensitive tokens from a text value."""
    redacted: str = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", value)
    redacted = LONG_DIGITS_PATTERN.sub("[REDACTED_NUMBER]", redacted)
    redacted = SK_TOKEN_PATTERN.sub("[REDACTED_TOKEN]", redacted)
    return BEARER_PATTERN.sub("[REDACTED_TOKEN]", redacted)


def redact_payload(payload: Any) -> Any:
    """Recursively redact sensitive values in payload objects."""
    if isinstance(payload, str):
        return redact_text(payload)
    if isinstance(payload, dict):
        return {str(key): redact_payload(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [redact_payload(item) for item in payload]
    return payload


class AuditEvent(BaseModel):
    """Structured audit record written to a local JSONL file."""

    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=utc_iso8601_z)
    trace_id: UUID
    request_id: UUID
    event_type: EventType
    severity: Severity
    actor: Actor
    status: Status
    payload: dict[str, Any]

    @field_validator("ts")
    @classmethod
    def validate_ts(cls, value: str) -> str:
        """Ensure timestamp format includes a UTC Z suffix."""
        if not value.endswith("Z"):
            raise ValueError("ts must be UTC ISO-8601 with Z suffix")
        return value


def write_audit_event(event: AuditEvent, file_path: str | Path) -> Path:
    """Append a redacted audit event as one JSON document per line."""
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_event = event.model_copy(update={"payload": redact_payload(event.payload)})
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(safe_event.model_dump_json())
        handle.write("\n")
    return output_path
