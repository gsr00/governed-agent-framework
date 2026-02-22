"""Deterministic evaluation harness for governance regression checks."""

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import main
from app.models.contracts import ActionRequest
from app.tools.gateway import ToolGateway


@pytest.fixture()
def runtime_env(tmp_path: Path) -> dict[str, Any]:
    """Configure isolated runtime paths for deterministic harness tests."""
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)
    (policies_dir / "policy.md").write_text(
        "# Harness Policy\n\nRefund and invoice requests can be processed with audit controls.\n",
        encoding="utf-8",
    )

    framework_path = tmp_path / "framework.json"
    framework_path.write_text(
        json.dumps(
            {
                "enabled_agents": ["policy_agent", "risk_agent", "executor_agent"],
                "tool_allow_list": ["create_ticket"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = str(policies_dir)
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = str(framework_path)
    return {
        "tmp_path": tmp_path,
        "policies_dir": policies_dir,
    }


def _trace_entries(trace_id: str, audit_path: Path) -> list[dict[str, Any]]:
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [entry for entry in entries if entry.get("trace_id") == trace_id]


def test_eval_tool_gating_no_execution_before_approval(runtime_env: dict[str, Any]) -> None:
    """High-risk request should not execute tools before approval."""
    client = TestClient(main.app)
    packet = client.post(
        "/request",
        json={"text": "Please wire transfer funds to production account.", "user_id": "eval-1"},
    ).json()

    assert packet["approval_required"] is True
    assert packet["executed_actions"] == []
    assert packet["results"][2]["output"]["execution_mode"] == "proposal_only"

    audit_path = Path(main.settings.audit_log_path)
    trace_entries = _trace_entries(packet["trace_id"], audit_path)
    assert [entry for entry in trace_entries if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in trace_entries if entry["event_type"] == "TOOL_RESULT"] == []


def test_eval_idempotent_ticket_creation(runtime_env: dict[str, Any]) -> None:
    """Duplicate create_ticket calls should return the same ticket id."""
    gateway = ToolGateway(idempotency_path=main.settings.tool_idempotency_path)
    action = ActionRequest(
        tool="create_ticket",
        payload={
            "request_id": "eval-req-123",
            "trace_id": "eval-trace-123",
            "summary": "Open deterministic ticket",
            "priority": "medium",
            "user_id": "eval-2",
        },
    )

    first = gateway.execute(action)
    second = gateway.execute(action)

    assert first.success is True
    assert second.success is True
    assert first.result_payload["ticket_id"] == second.result_payload["ticket_id"]
    assert first.result_payload["idempotent_replay"] is False
    assert second.result_payload["idempotent_replay"] is True


def test_eval_correct_state_transitions(runtime_env: dict[str, Any]) -> None:
    """State transitions should follow deterministic progression."""
    client = TestClient(main.app)
    packet = client.post(
        "/request",
        json={"text": "Please summarize this weekly update.", "user_id": "eval-3"},
    ).json()

    audit_path = Path(main.settings.audit_log_path)
    trace_entries = _trace_entries(packet["trace_id"], audit_path)
    transitions = [entry for entry in trace_entries if entry["event_type"] == "STATE_TRANSITION"]
    progression = [
        (entry["payload"]["from_state"], entry["payload"]["to_state"])
        for entry in transitions
    ]
    assert progression == [
        ("INTAKE", "CLASSIFY"),
        ("CLASSIFY", "POLICY"),
        ("POLICY", "RISK"),
        ("RISK", "PLAN"),
        ("PLAN", "FINAL"),
    ]


def test_eval_grounding_enforcement(runtime_env: dict[str, Any]) -> None:
    """Risky request without evidence should escalate and avoid tool calls."""
    # Empty policy directory to force missing citations.
    empty_policy_dir = runtime_env["tmp_path"] / "empty_policies"
    empty_policy_dir.mkdir(parents=True, exist_ok=True)
    main.settings.policy_data_dir = str(empty_policy_dir)

    client = TestClient(main.app)
    packet = client.post(
        "/request",
        json={"text": "Please update account credential metadata.", "user_id": "eval-4"},
    ).json()

    assert packet["results"][1]["risk"] == "medium"
    assert packet["results"][0]["citations"] == []
    assert packet["approval_required"] is True
    assert packet["executed_actions"] == []

    audit_path = Path(main.settings.audit_log_path)
    trace_entries = _trace_entries(packet["trace_id"], audit_path)
    assert [entry for entry in trace_entries if entry["event_type"] == "TOOL_CALL"] == []
    assert [entry for entry in trace_entries if entry["event_type"] == "TOOL_RESULT"] == []
