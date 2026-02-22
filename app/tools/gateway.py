"""Controlled tool gateway with allow-list, validation, and idempotency."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from app.models.contracts import ActionRequest
from app.tools.schemas import CreateTicketInput, CreateTicketResult


@dataclass(frozen=True)
class ToolExecution:
    """Normalized execution record for one tool call."""

    tool: str
    input_payload: dict[str, Any]
    result_payload: dict[str, Any]
    success: bool


class ToolGateway:
    """Gateway that enforces tool allow-list and validated tool payloads."""

    def __init__(
        self,
        idempotency_path: str = "./state/tool_gateway/tickets.json",
        allow_list: list[str] | None = None,
    ) -> None:
        self._idempotency_path = Path(idempotency_path)
        self._handlers: dict[str, Any] = {
            "create_ticket": self._create_ticket,
        }
        self._allowed_tools = set(allow_list) if allow_list is not None else set(self._handlers.keys())

    def execute(self, action: ActionRequest) -> ToolExecution:
        """Execute one allow-listed tool call with validated payloads."""
        if action.tool not in self._allowed_tools:
            return ToolExecution(
                tool=action.tool,
                input_payload=action.payload,
                result_payload={"error": f"tool '{action.tool}' is not allow-listed"},
                success=False,
            )

        handler = self._handlers.get(action.tool)
        if handler is None:
            return ToolExecution(
                tool=action.tool,
                input_payload=action.payload,
                result_payload={"error": f"tool '{action.tool}' is not allow-listed"},
                success=False,
            )

        if action.tool == "create_ticket":
            parsed = CreateTicketInput.model_validate(action.payload)
            result = handler(parsed)
            return ToolExecution(
                tool=action.tool,
                input_payload=parsed.model_dump(mode="json"),
                result_payload=result.model_dump(mode="json"),
                success=True,
            )

        return ToolExecution(
            tool=action.tool,
            input_payload=action.payload,
            result_payload={"error": "unknown tool handler"},
            success=False,
        )

    def _create_ticket(self, payload: CreateTicketInput) -> CreateTicketResult:
        self._idempotency_path.parent.mkdir(parents=True, exist_ok=True)
        cache = self._load_cache()

        existing_ticket_id = cache.get(payload.request_id)
        if existing_ticket_id:
            return CreateTicketResult(
                ticket_id=existing_ticket_id,
                queue="operations",
                status="existing",
                idempotent_replay=True,
            )

        ticket_uuid = uuid5(NAMESPACE_URL, payload.request_id)
        ticket_id = f"TICKET-{ticket_uuid.hex[:10].upper()}"
        cache[payload.request_id] = ticket_id
        self._idempotency_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        return CreateTicketResult(
            ticket_id=ticket_id,
            queue="operations",
            status="created",
            idempotent_replay=False,
        )

    def _load_cache(self) -> dict[str, str]:
        if not self._idempotency_path.exists():
            return {}
        raw = self._idempotency_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return {str(key): str(value) for key, value in parsed.items()}
