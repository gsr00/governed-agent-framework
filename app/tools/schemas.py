"""Pydantic schemas for tool input/output validation."""

from pydantic import BaseModel, ConfigDict, Field


class CreateTicketInput(BaseModel):
    """Validated payload for create_ticket tool calls."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    trace_id: str
    summary: str = Field(min_length=1, max_length=280)
    priority: str = Field(pattern="^(low|medium|high)$")
    user_id: str | None = None


class CreateTicketResult(BaseModel):
    """Normalized result for create_ticket tool calls."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    queue: str
    status: str
    idempotent_replay: bool
