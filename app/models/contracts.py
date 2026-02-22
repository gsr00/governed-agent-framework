"""Pydantic contracts used as the source of truth for API schemas."""

from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class StrictContract(BaseModel):
    """Base model that rejects undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class HealthContract(StrictContract):
    """Contract for health and readiness responses."""

    status: str
    environment: str


class HealthStatusContract(StrictContract):
    """Minimal contract for health probes used by Lab 0 acceptance tests."""

    status: str


class UserRequest(StrictContract):
    """Incoming user request for multi-agent decisioning."""

    text: str
    user_id: str | None = None


class Citation(StrictContract):
    """Reference to evidence used by an agent result."""

    doc_id: str
    title: str
    version: str
    chunk_id: str


class AgentResult(StrictContract):
    """Standardized output from an individual agent."""

    agent: str
    output: dict[str, Any]
    citations: list[Citation] = Field(default_factory=list)
    risk: str | None = None


class ActionRequest(StrictContract):
    """Tool invocation request produced by planning or execution layers."""

    tool: str
    payload: dict[str, Any]


class DecisionPacket(StrictContract):
    """Final decision artifact persisted per lifecycle state."""

    request_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID = Field(default_factory=uuid4)
    intent: str
    results: list[AgentResult] = Field(default_factory=list)
    plan: list[str] = Field(default_factory=list)
    approval_required: bool
    executed_actions: list[ActionRequest] = Field(default_factory=list)
    final_answer: str
