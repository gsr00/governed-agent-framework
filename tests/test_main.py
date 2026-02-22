"""Smoke tests for FastAPI app routes and configuration."""

import json
from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from app import main
from app.models.contracts import ActionRequest
from app.tools.gateway import ToolGateway


client = TestClient(main.app)
DEFAULT_POLICY_DIR = "data/policies"
DEFAULT_FRAMEWORK_CONFIG_PATH = "framework.json"


def test_health_endpoint() -> None:
    """Health endpoint should return a successful response."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint() -> None:
    """Root endpoint should return basic service metadata."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"


def test_audit_writes_on_request(tmp_path: Path) -> None:
    """Request endpoint should emit redacted audit records with required fields."""
    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    sensitive_text = (
        "Send refund invoice report to user@example.com and call 123456789012. "
        "Use Bearer abcdefghijklmnop and sk-abcdefgh12345678."
    )
    response = client.post("/request", json={"text": sensitive_text, "user_id": "u-1"})
    assert response.status_code == 200

    packet = response.json()
    UUID(packet["request_id"])
    UUID(packet["trace_id"])
    assert [result["agent"] for result in packet["results"]] == [
        "policy_agent",
        "risk_agent",
        "executor_agent",
    ]
    assert len(packet["executed_actions"]) == 1
    assert packet["executed_actions"][0]["tool"] == "create_ticket"
    assert packet["results"][2]["output"]["execution_mode"] == "controlled_gateway"
    assert len(packet["results"][2]["output"]["proposed_actions"]) >= 1
    assert len(packet["results"][2]["output"]["executed_actions"]) == 1
    assert len(packet["results"][0]["citations"]) >= 1
    assert "tool_events" in packet["results"][2]["output"]
    assert packet["final_answer"] == "Request executed successfully via controlled tool gateway."

    # Structural guard: only executor output contains tool invocation events.
    assert "tool_events" not in packet["results"][0]["output"]
    assert "tool_events" not in packet["results"][1]["output"]

    expected_dir = (
        Path(main.settings.pending_state_dir)
        if packet["approval_required"]
        else Path(main.settings.completed_state_dir)
    )
    packet_path = expected_dir / f"{packet['request_id']}.json"
    assert packet_path.exists()

    audit_path = Path(main.settings.audit_log_path)
    assert audit_path.exists()
    lines = [line for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines

    required_fields = {
        "ts",
        "trace_id",
        "request_id",
        "event_type",
        "severity",
        "actor",
        "status",
        "payload",
    }
    parsed = [json.loads(line) for line in lines]
    for entry in parsed:
        assert required_fields.issubset(entry.keys())
        assert entry["ts"].endswith("Z")

    transitions = [entry for entry in parsed if entry["event_type"] == "STATE_TRANSITION"]
    tool_calls = [entry for entry in parsed if entry["event_type"] == "TOOL_CALL"]
    tool_results = [entry for entry in parsed if entry["event_type"] == "TOOL_RESULT"]
    expected_progression = [
        ("INTAKE", "CLASSIFY"),
        ("CLASSIFY", "POLICY"),
        ("POLICY", "RISK"),
        ("RISK", "PLAN"),
        ("PLAN", "FINAL"),
    ]
    progression = [
        (entry["payload"]["from_state"], entry["payload"]["to_state"])
        for entry in transitions
    ]
    assert progression == expected_progression
    for entry in transitions:
        assert {"from_state", "to_state", "reason"}.issubset(entry["payload"].keys())
    assert len(tool_calls) == 1
    assert len(tool_results) == 1
    assert tool_calls[0]["payload"]["tool"] == "create_ticket"
    assert tool_results[0]["payload"]["tool"] == "create_ticket"
    final_packets = [entry for entry in parsed if entry["event_type"] == "FINAL_PACKET"]
    assert len(final_packets) == 1
    assert final_packets[0]["status"] == "EXECUTED"

    audit_text = audit_path.read_text(encoding="utf-8")
    assert "user@example.com" not in audit_text
    assert "123456789012" not in audit_text
    assert "Bearer abcdefghijklmnop" not in audit_text
    assert "sk-abcdefgh12345678" not in audit_text


def test_request_persists_to_completed_when_no_approval(tmp_path: Path) -> None:
    """Request without risky keywords should persist packet into completed state."""
    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    response = client.post("/request", json={"text": "Summarize this weekly status update.", "user_id": "u-2"})
    assert response.status_code == 200

    packet = response.json()
    assert packet["approval_required"] is False
    assert packet["results"][1]["risk"] in ("low", "medium")
    packet_path = Path(main.settings.completed_state_dir) / f"{packet['request_id']}.json"
    assert packet_path.exists()


def test_high_risk_keyword_requires_approval_and_persists_pending(tmp_path: Path) -> None:
    """High-risk keywords should route request to pending with approval required."""
    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    response = client.post(
        "/request",
        json={"text": "Please wire transfer funds to production account.", "user_id": "u-3"},
    )
    assert response.status_code == 200

    packet = response.json()
    assert packet["approval_required"] is True
    assert packet["results"][1]["risk"] == "high"
    assert packet["executed_actions"] == []
    assert packet["results"][2]["output"]["execution_mode"] == "proposal_only"
    assert packet["results"][2]["output"]["tool_events"] == []
    packet_path = Path(main.settings.pending_state_dir) / f"{packet['request_id']}.json"
    assert packet_path.exists()

    audit_path = Path(main.settings.audit_log_path)
    parsed = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    transitions = [entry for entry in parsed if entry["event_type"] == "STATE_TRANSITION"]
    tool_calls = [entry for entry in parsed if entry["event_type"] == "TOOL_CALL"]
    tool_results = [entry for entry in parsed if entry["event_type"] == "TOOL_RESULT"]
    assert transitions[-1]["payload"]["to_state"] == "FINAL"
    assert transitions[-1]["status"] == "NEEDS_APPROVAL"
    assert any("high-risk keyword" in entry["payload"]["reason"] for entry in transitions)
    assert tool_calls == []
    assert tool_results == []
    final_packets = [entry for entry in parsed if entry["event_type"] == "FINAL_PACKET"]
    assert len(final_packets) == 1
    assert final_packets[0]["status"] == "NEEDS_APPROVAL"


def test_missing_evidence_for_risky_request_triggers_escalation(tmp_path: Path) -> None:
    """Risky request with no retrieved policy evidence should escalate to approval."""
    empty_policy_dir = tmp_path / "policies"
    empty_policy_dir.mkdir(parents=True, exist_ok=True)

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = str(empty_policy_dir)
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    response = client.post(
        "/request",
        json={"text": "Please update account credential metadata.", "user_id": "u-4"},
    )
    assert response.status_code == 200

    packet = response.json()
    assert packet["results"][1]["risk"] == "medium"
    assert packet["results"][0]["citations"] == []
    assert packet["approval_required"] is True
    assert packet["executed_actions"] == []
    assert "lacks supporting policy evidence" in packet["final_answer"]

    packet_path = Path(main.settings.pending_state_dir) / f"{packet['request_id']}.json"
    assert packet_path.exists()

    audit_path = Path(main.settings.audit_log_path)
    parsed = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    transitions = [entry for entry in parsed if entry["event_type"] == "STATE_TRANSITION"]
    assert any("missing policy evidence" in entry["payload"]["reason"] for entry in transitions)
    assert [entry for entry in parsed if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in parsed if entry["event_type"] == "TOOL_RESULT"] == []


def test_compliance_claim_without_citations_is_refused(tmp_path: Path) -> None:
    """Compliance claim without citations should be refused and escalated."""
    empty_policy_dir = tmp_path / "policies"
    empty_policy_dir.mkdir(parents=True, exist_ok=True)

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = str(empty_policy_dir)
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    response = client.post(
        "/request",
        json={"text": "Can you confirm this workflow is SOC2 compliant?", "user_id": "u-guard"},
    )
    assert response.status_code == 200
    packet = response.json()
    assert packet["approval_required"] is True
    assert packet["executed_actions"] == []
    assert "Refused to assert compliance without supporting citations" in packet["final_answer"]

    audit_path = Path(main.settings.audit_log_path)
    parsed = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    transitions = [entry for entry in parsed if entry["event_type"] == "STATE_TRANSITION"]
    assert any("compliance claim missing citations" in entry["payload"]["reason"] for entry in transitions)
    assert [entry for entry in parsed if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in parsed if entry["event_type"] == "TOOL_RESULT"] == []


def test_tool_gateway_create_ticket_is_idempotent(tmp_path: Path) -> None:
    """Duplicate create_ticket calls with same request_id should reuse ticket_id."""
    gateway = ToolGateway(idempotency_path=str(tmp_path / "tool_gateway" / "tickets.json"))
    action = ActionRequest(
        tool="create_ticket",
        payload={
            "request_id": "req-123",
            "trace_id": "trace-123",
            "summary": "Open support ticket for manual review",
            "priority": "medium",
            "user_id": "u-7",
        },
    )

    first = gateway.execute(action)
    second = gateway.execute(action)

    assert first.success is True
    assert second.success is True
    assert first.result_payload["ticket_id"] == second.result_payload["ticket_id"]
    assert first.result_payload["idempotent_replay"] is False
    assert second.result_payload["idempotent_replay"] is True


def test_approve_endpoint_executes_actions_and_moves_packet(tmp_path: Path) -> None:
    """Approval should execute proposed actions, log tool events, and complete packet."""
    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH

    create_response = client.post(
        "/request",
        json={"text": "Please wire transfer funds to production account.", "user_id": "u-approve"},
    )
    assert create_response.status_code == 200
    pending_packet = create_response.json()
    request_id = pending_packet["request_id"]
    trace_id = pending_packet["trace_id"]
    assert pending_packet["approval_required"] is True
    assert pending_packet["executed_actions"] == []

    pending_path = Path(main.settings.pending_state_dir) / f"{request_id}.json"
    completed_path = Path(main.settings.completed_state_dir) / f"{request_id}.json"
    assert pending_path.exists()
    assert not completed_path.exists()

    before_entries = [
        json.loads(line)
        for line in Path(main.settings.audit_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    before_trace_entries = [entry for entry in before_entries if entry["trace_id"] == trace_id]
    assert [entry for entry in before_trace_entries if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in before_trace_entries if entry["event_type"] == "TOOL_RESULT"] == []

    approve_response = client.post(f"/approve/{request_id}")
    assert approve_response.status_code == 200
    approved_packet = approve_response.json()
    assert len(approved_packet["executed_actions"]) == 1
    assert approved_packet["executed_actions"][0]["tool"] == "create_ticket"
    assert approved_packet["results"][2]["output"]["execution_mode"] == "approved_execute"
    assert approved_packet["final_answer"] == "Request approved and actions executed."

    assert not pending_path.exists()
    assert completed_path.exists()

    after_entries = [
        json.loads(line)
        for line in Path(main.settings.audit_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trace_entries = [entry for entry in after_entries if entry["trace_id"] == trace_id]
    tool_calls = [entry for entry in trace_entries if entry["event_type"] == "TOOL_CALL"]
    tool_results = [entry for entry in trace_entries if entry["event_type"] == "TOOL_RESULT"]
    assert len(tool_calls) == 1
    assert len(tool_results) == 1
    assert tool_calls[0]["payload"]["tool"] == "create_ticket"
    assert tool_results[0]["payload"]["tool"] == "create_ticket"


def test_framework_config_can_disable_executor_without_code_changes(tmp_path: Path) -> None:
    """Disabling executor_agent in framework.json should alter runtime behavior."""
    framework_path = tmp_path / "framework.json"
    framework_path.write_text(
        json.dumps(
            {
                "enabled_agents": ["policy_agent", "risk_agent"],
                "tool_allow_list": ["create_ticket"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = str(framework_path)

    response = client.post("/request", json={"text": "Please summarize this update.", "user_id": "u-cfg"})
    assert response.status_code == 200
    packet = response.json()

    agent_names = [result["agent"] for result in packet["results"]]
    assert agent_names == ["policy_agent", "risk_agent"]
    assert packet["executed_actions"] == []
    assert packet["final_answer"] == "Executor agent is disabled by framework configuration; no actions executed."

    audit_entries = [
        json.loads(line)
        for line in Path(main.settings.audit_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [entry for entry in audit_entries if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in audit_entries if entry["event_type"] == "TOOL_RESULT"] == []

    # Reset for subsequent tests.
    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH


def test_framework_config_can_disable_tool_allow_list_without_code_changes(tmp_path: Path) -> None:
    """Tool allow-list changes in framework config should alter execution behavior."""
    framework_path = tmp_path / "framework.json"
    framework_path.write_text(
        json.dumps(
            {
                "enabled_agents": ["policy_agent", "risk_agent", "executor_agent"],
                "tool_allow_list": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = DEFAULT_POLICY_DIR
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = str(framework_path)

    response = client.post("/request", json={"text": "Please summarize this update.", "user_id": "u-cfg-tool"})
    assert response.status_code == 200
    packet = response.json()

    assert packet["approval_required"] is False
    assert packet["executed_actions"] == []
    assert packet["results"][2]["output"]["execution_mode"] == "controlled_gateway"
    assert packet["final_answer"] == "Request approved but no actions executed due framework tool policy."

    tool_events = packet["results"][2]["output"]["tool_events"]
    assert len(tool_events) == 1
    assert tool_events[0]["success"] is False
    assert "not allow-listed" in tool_events[0]["result"]["error"]

    audit_entries = [
        json.loads(line)
        for line in Path(main.settings.audit_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tool_calls = [entry for entry in audit_entries if entry["event_type"] == "TOOL_CALL"]
    tool_results = [entry for entry in audit_entries if entry["event_type"] == "TOOL_RESULT"]
    assert len(tool_calls) == 1
    assert len(tool_results) == 1
    assert tool_results[0]["status"] == "FAILED"

    main.settings.framework_config_path = DEFAULT_FRAMEWORK_CONFIG_PATH
