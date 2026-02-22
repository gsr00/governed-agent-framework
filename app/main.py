"""FastAPI entry point for the Agentic AI service."""

from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException

from app.core.audit import Actor, AuditEvent, EventType, Severity, Status, write_audit_event
from app.core.config import get_settings
from app.core.framework import FrameworkConfig, load_framework_config
from app.core.logging import configure_logging
from app.agents import ExecutorAgent
from app.models.contracts import (
    ActionRequest,
    AgentResult,
    DecisionPacket,
    HealthContract,
    HealthStatusContract,
    UserRequest,
)
from app.orchestrator.state_machine import State, handle_request
from app.tools.gateway import ToolGateway

settings = get_settings()
logger = configure_logging(settings.log_level)
_startup_framework_config = load_framework_config(settings.framework_config_path)

app = FastAPI(title=settings.app_name)


@app.get("/", response_model=HealthContract)
def read_root() -> HealthContract:
    """Return basic service metadata."""
    logger.debug("root endpoint called")
    return HealthContract(status="ok", environment=settings.app_env)


@app.get("/health", response_model=HealthStatusContract)
def health_check() -> HealthStatusContract:
    """Return a simple health response for local probes."""
    logger.debug("health endpoint called")
    return HealthStatusContract(status="ok")


def persist_decision_packet(packet: DecisionPacket) -> Path:
    """Persist the decision packet into pending or completed state folder."""
    directory = Path(settings.pending_state_dir if packet.approval_required else settings.completed_state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = directory / f"{packet.request_id}.json"
    output_path.write_text(packet.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def extract_executor_tool_events(packet: DecisionPacket) -> list[dict[str, object]]:
    """Extract executor tool events from a decision packet."""
    for result in packet.results:
        if result.agent != "executor_agent":
            continue
        raw_events = result.output.get("tool_events", [])
        if isinstance(raw_events, list):
            return [event for event in raw_events if isinstance(event, dict)]
    return []


def audit_tool_events(trace_id: UUID, request_id: UUID, tool_events: list[dict[str, object]]) -> None:
    """Write TOOL_CALL and TOOL_RESULT events for executed tool actions."""
    for tool_event in tool_events:
        tool_name = str(tool_event.get("tool", "unknown_tool"))
        tool_input = tool_event.get("input", {})
        tool_result = tool_event.get("result", {})
        success = bool(tool_event.get("success", False))
        write_audit_event(
            AuditEvent(
                trace_id=trace_id,
                request_id=request_id,
                event_type=EventType.TOOL_CALL,
                severity=Severity.INFO,
                actor=Actor.TOOL_GATEWAY,
                status=Status.OK,
                payload={
                    "tool": tool_name,
                    "input": tool_input,
                },
            ),
            settings.audit_log_path,
        )
        write_audit_event(
            AuditEvent(
                trace_id=trace_id,
                request_id=request_id,
                event_type=EventType.TOOL_RESULT,
                severity=Severity.INFO if success else Severity.ERROR,
                actor=Actor.TOOL_GATEWAY,
                status=Status.EXECUTED if success else Status.FAILED,
                payload={
                    "tool": tool_name,
                    "result": tool_result,
                    "success": success,
                },
            ),
            settings.audit_log_path,
        )


def replace_executor_result(packet: DecisionPacket, new_result: AgentResult) -> DecisionPacket:
    """Return packet with executor agent result replaced by new value."""
    updated_results = []
    for result in packet.results:
        if result.agent == "executor_agent":
            updated_results.append(new_result)
        else:
            updated_results.append(result)
    return packet.model_copy(update={"results": updated_results})


@app.post("/request", response_model=DecisionPacket)
def create_request(user_request: UserRequest) -> DecisionPacket:
    """Create a request decision packet, audit it, and persist lifecycle state."""
    request_id = uuid4()
    trace_id = uuid4()
    packet, transitions = handle_request(
        user_request,
        request_id=request_id,
        trace_id=trace_id,
        policy_dir=settings.policy_data_dir,
        tool_idempotency_path=settings.tool_idempotency_path,
        framework_config=load_framework_config(settings.framework_config_path),
    )
    transition_status: Status = Status.NEEDS_APPROVAL if packet.approval_required else Status.EXECUTED

    write_audit_event(
        AuditEvent(
            trace_id=trace_id,
            request_id=request_id,
            event_type=EventType.INTAKE,
            severity=Severity.INFO,
            actor=Actor.API,
            status=Status.OK,
            payload=user_request.model_dump(mode="json"),
        ),
        settings.audit_log_path,
    )

    for transition in transitions:
        state_status = (
            transition_status if transition.to_state == State.FINAL else Status.OK
        )
        write_audit_event(
            AuditEvent(
                trace_id=trace_id,
                request_id=request_id,
                event_type=EventType.STATE_TRANSITION,
                severity=Severity.INFO,
                actor=Actor.ORCHESTRATOR,
                status=state_status,
                payload={
                    "from_state": transition.from_state.value,
                    "to_state": transition.to_state.value,
                    "reason": transition.reason,
                },
            ),
            settings.audit_log_path,
        )

    audit_tool_events(trace_id, request_id, extract_executor_tool_events(packet))

    persisted_path = persist_decision_packet(packet)
    write_audit_event(
        AuditEvent(
            trace_id=trace_id,
            request_id=request_id,
            event_type=EventType.FINAL_PACKET,
            severity=Severity.INFO,
            actor=Actor.ORCHESTRATOR,
            status=transition_status,
            payload={
                "packet": packet.model_dump(mode="json"),
                "persisted_path": str(persisted_path),
            },
        ),
        settings.audit_log_path,
    )
    return packet


@app.post("/approve/{request_id}", response_model=DecisionPacket)
def approve_request(request_id: UUID) -> DecisionPacket:
    """Approve a pending request and execute its proposed actions."""
    pending_path = Path(settings.pending_state_dir) / f"{request_id}.json"
    completed_path = Path(settings.completed_state_dir) / f"{request_id}.json"
    framework_config: FrameworkConfig = load_framework_config(settings.framework_config_path)

    if not pending_path.exists():
        if completed_path.exists():
            return DecisionPacket.model_validate_json(completed_path.read_text(encoding="utf-8"))
        raise HTTPException(status_code=404, detail=f"pending request {request_id} not found")

    packet = DecisionPacket.model_validate_json(pending_path.read_text(encoding="utf-8"))
    proposed_actions: list[ActionRequest] = []
    for result in packet.results:
        if result.agent != "executor_agent":
            continue
        raw_actions = result.output.get("proposed_actions", [])
        if isinstance(raw_actions, list):
            proposed_actions = [ActionRequest.model_validate(action) for action in raw_actions]
        break

    write_audit_event(
        AuditEvent(
            trace_id=packet.trace_id,
            request_id=packet.request_id,
            event_type=EventType.STATE_TRANSITION,
            severity=Severity.INFO,
            actor=Actor.ORCHESTRATOR,
            status=Status.OK,
            payload={
                "from_state": "PENDING_APPROVAL",
                "to_state": "APPROVED_EXECUTION",
                "reason": "manual approval received",
            },
        ),
        settings.audit_log_path,
    )

    if not framework_config.is_agent_enabled("executor_agent"):
        raise HTTPException(status_code=409, detail="executor_agent is disabled by framework config")

    executor = ExecutorAgent(
        tool_gateway=ToolGateway(
            idempotency_path=settings.tool_idempotency_path,
            allow_list=framework_config.tool_allow_list,
        ),
    )
    executed_result = executor.execute_proposed_actions(proposed_actions)
    packet = replace_executor_result(packet, executed_result)
    executed_actions = [
        ActionRequest.model_validate(action)
        for action in executed_result.output.get("executed_actions", [])
    ]
    packet = packet.model_copy(
        update={
            "executed_actions": executed_actions,
            "final_answer": "Request approved and actions executed.",
        },
    )

    audit_tool_events(packet.trace_id, packet.request_id, extract_executor_tool_events(packet))

    completed_path.parent.mkdir(parents=True, exist_ok=True)
    completed_path.write_text(packet.model_dump_json(indent=2), encoding="utf-8")
    pending_path.unlink()

    write_audit_event(
        AuditEvent(
            trace_id=packet.trace_id,
            request_id=packet.request_id,
            event_type=EventType.STATE_TRANSITION,
            severity=Severity.INFO,
            actor=Actor.ORCHESTRATOR,
            status=Status.EXECUTED,
            payload={
                "from_state": "PENDING_APPROVAL",
                "to_state": "COMPLETED",
                "reason": "approved actions executed and packet moved to completed",
                "persisted_path": str(completed_path),
            },
        ),
        settings.audit_log_path,
    )

    write_audit_event(
        AuditEvent(
            trace_id=packet.trace_id,
            request_id=packet.request_id,
            event_type=EventType.FINAL_PACKET,
            severity=Severity.INFO,
            actor=Actor.ORCHESTRATOR,
            status=Status.EXECUTED,
            payload={
                "packet": packet.model_dump(mode="json"),
                "persisted_path": str(completed_path),
            },
        ),
        settings.audit_log_path,
    )
    return packet
