"""Lab 11 tests for PolicyAgent LLM + evidence behavior."""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agents import PolicyAgent
from app.core.config import get_settings
from app.llm import openai_client
from app.rag import LocalPolicyRetriever


class _FakeOpenAIError(Exception):
    """Fake SDK error type."""


class _FakeResponse:
    """Fake response object matching OpenAI response shape."""

    def __init__(self, output_parsed: Any) -> None:
        self.output_parsed = output_parsed
        self.id = "resp_lab11"


class _FakeResponses:
    """Fake `.responses.parse(...)` implementation."""

    def __init__(self, output: dict[str, Any]) -> None:
        self._output = output

    def parse(self, **_: Any) -> _FakeResponse:
        return _FakeResponse(self._output)


class _FakeOpenAI:
    """Fake OpenAI client with deterministic parse output."""

    def __init__(self, api_key: str, output: dict[str, Any]) -> None:
        self.api_key = api_key
        self.responses = _FakeResponses(output)


def _read_audit(path: Path) -> list[dict[str, Any]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_policy_agent_with_evidence_returns_structured_output_and_citations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With evidence, policy agent should return structured LLM output and citations."""
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir(parents=True, exist_ok=True)
    (policy_dir / "support.md").write_text(
        "# Support Policy\n\nRefund and invoice requests are allowed with audit tracking.\n",
        encoding="utf-8",
    )

    audit_path = tmp_path / "audit" / "audit.jsonl"
    settings = get_settings()
    settings.audit_log_path = str(audit_path)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-lab11")
    monkeypatch.setattr(
        openai_client,
        "_load_openai_sdk",
        lambda: (
            lambda api_key: _FakeOpenAI(
                api_key=api_key,
                output={
                    "decision": "allow",
                    "rationale": "Evidence supports routine support handling.",
                    "controls": ["audit_required"],
                },
            ),
            _FakeOpenAIError,
        ),
    )

    trace_id = uuid4()
    request_id = uuid4()
    result = PolicyAgent(retriever=LocalPolicyRetriever(policy_dir=policy_dir)).run(
        "Please process a refund invoice request.",
        {
            "intent": "support_request",
            "trace_id": str(trace_id),
            "request_id": str(request_id),
            "policy_dir": str(policy_dir),
        },
    )

    assert result.output["mode"] == "llm_grounded"
    assert result.output["policy_decision"] == "allow"
    assert result.output["controls"] == ["audit_required"]
    assert len(result.citations) >= 1

    entries = _read_audit(audit_path)
    assert [entry["event_type"] for entry in entries] == ["LLM_CALL", "LLM_RESULT"]
    assert entries[0]["trace_id"] == str(trace_id)
    assert entries[0]["request_id"] == str(request_id)
    assert entries[0]["actor"] == "policy_agent"
    assert entries[1]["event_type"] == "LLM_RESULT"
    assert entries[1]["status"] == "OK"


def test_policy_agent_without_evidence_for_risky_request_escalates(tmp_path: Path) -> None:
    """Risky request with no evidence should refuse/escalate without LLM call."""
    called = False

    def fake_structured_generator(_: str, __: str, ___: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return {
            "decision": "allow",
            "rationale": "should not be used",
            "controls": [],
        }

    empty_policy_dir = tmp_path / "empty_policies"
    empty_policy_dir.mkdir(parents=True, exist_ok=True)

    result = PolicyAgent(
        retriever=LocalPolicyRetriever(policy_dir=empty_policy_dir),
        structured_generator=fake_structured_generator,
    ).run(
        "Please update account credential metadata.",
        {
            "intent": "general_request",
            "trace_id": str(uuid4()),
            "request_id": str(uuid4()),
            "policy_dir": str(empty_policy_dir),
        },
    )

    assert called is False
    assert result.output["mode"] == "llm_grounded_refusal"
    assert result.output["policy_decision"] == "escalate"
    assert result.output["risk_level"] == "medium"
    assert result.citations == []


def test_request_audit_includes_llm_events_and_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Request flow should include LLM events tied to trace before final packet."""
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)
    (policies_dir / "ops.md").write_text(
        "# Operations Policy\n\nRefund invoice actions are allowed with ticketing controls.\n",
        encoding="utf-8",
    )

    main.settings.audit_log_path = str(tmp_path / "audit" / "audit.jsonl")
    main.settings.pending_state_dir = str(tmp_path / "state" / "pending")
    main.settings.completed_state_dir = str(tmp_path / "state" / "completed")
    main.settings.policy_data_dir = str(policies_dir)
    main.settings.tool_idempotency_path = str(tmp_path / "state" / "tool_gateway" / "tickets.json")
    main.settings.framework_config_path = "framework.json"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-lab11")
    monkeypatch.setattr(
        openai_client,
        "_load_openai_sdk",
        lambda: (
            lambda api_key: _FakeOpenAI(
                api_key=api_key,
                output={
                    "decision": "allow",
                    "rationale": "Grounded evidence supports request handling.",
                    "controls": ["audit_required"],
                },
            ),
            _FakeOpenAIError,
        ),
    )

    client = TestClient(main.app)
    response = client.post(
        "/request",
        json={"text": "Please process a refund invoice summary.", "user_id": "lab11-user"},
    )
    assert response.status_code == 200
    packet = response.json()
    assert packet["approval_required"] is False
    assert len(packet["results"][0]["citations"]) >= 1
    assert packet["results"][0]["output"]["mode"] == "llm_grounded"

    entries = _read_audit(Path(main.settings.audit_log_path))
    trace_entries = [entry for entry in entries if entry["trace_id"] == packet["trace_id"]]
    event_types = [entry["event_type"] for entry in trace_entries]
    assert "LLM_CALL" in event_types
    assert "LLM_RESULT" in event_types
    assert "FINAL_PACKET" in event_types
    assert event_types.index("LLM_CALL") < event_types.index("LLM_RESULT")
    assert event_types.index("LLM_RESULT") < event_types.index("FINAL_PACKET")
