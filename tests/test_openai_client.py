"""Tests for the dedicated OpenAI structured-output integration layer."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from app.core.config import get_settings
from app.llm import openai_client


class DemoSchema(BaseModel):
    """Simple schema used to validate structured model output."""

    decision: str
    confidence: int


class _FakeOpenAIError(Exception):
    """Fake SDK error type."""


class _FakeResponse:
    """Fake response object that mimics `response.output_parsed`."""

    def __init__(self, output_parsed: Any, response_id: str = "resp_123") -> None:
        self.output_parsed = output_parsed
        self.id = response_id


class _FakeResponses:
    """Fake `responses` namespace with deterministic parse behavior."""

    def __init__(self, output: Any | None = None, exc: Exception | None = None) -> None:
        self._output = output
        self._exc = exc

    def parse(self, **_: Any) -> _FakeResponse:
        if self._exc is not None:
            raise self._exc
        return _FakeResponse(self._output)


class _FakeOpenAI:
    """Fake OpenAI client exposing a `.responses.parse(...)` API."""

    def __init__(self, api_key: str, output: Any | None = None, exc: Exception | None = None) -> None:
        self.api_key = api_key
        self.responses = _FakeResponses(output=output, exc=exc)


def _read_events(audit_path: Path) -> list[dict[str, Any]]:
    lines = [line for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_generate_structured_returns_schema_valid_dict_and_audits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Structured output should validate and emit LLM_CALL + LLM_RESULT audit events."""
    audit_path = tmp_path / "audit" / "audit.jsonl"
    get_settings().audit_log_path = str(audit_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123456")
    monkeypatch.setattr(
        openai_client,
        "_load_openai_sdk",
        lambda: (
            lambda api_key: _FakeOpenAI(
                api_key=api_key,
                output={"decision": "approve", "confidence": 91},
            ),
            _FakeOpenAIError,
        ),
    )

    result = openai_client.generate_structured(
        instructions="Return a deterministic decision object.",
        input="Should we proceed with this low-risk request?",
        schema_model=DemoSchema,
    )

    assert result == {"decision": "approve", "confidence": 91}
    events = _read_events(audit_path)
    assert [entry["event_type"] for entry in events] == ["LLM_CALL", "LLM_RESULT"]
    assert events[0]["status"] == "OK"
    assert events[1]["status"] == "OK"

    # Metadata-only audit payloads: no raw prompt content should be logged.
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "Return a deterministic decision object." not in audit_text
    assert "Should we proceed with this low-risk request?" not in audit_text


def test_generate_structured_missing_api_key_fails_clearly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing OPENAI_API_KEY should raise a clear controlled error."""
    audit_path = tmp_path / "audit" / "audit.jsonl"
    get_settings().audit_log_path = str(audit_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(openai_client.MissingOpenAIAPIKeyError, match="OPENAI_API_KEY is missing"):
        openai_client.generate_structured(
            instructions="Return an object.",
            input="Do not include unsafe content.",
            schema_model=DemoSchema,
        )

    events = _read_events(audit_path)
    assert [entry["event_type"] for entry in events] == ["LLM_CALL", "LLM_RESULT"]
    assert events[1]["status"] == "FAILED"


def test_generate_structured_parse_failure_raises_controlled_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid structured output should raise StructuredOutputParseError and log failure."""
    audit_path = tmp_path / "audit" / "audit.jsonl"
    get_settings().audit_log_path = str(audit_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123456")
    monkeypatch.setattr(
        openai_client,
        "_load_openai_sdk",
        lambda: (
            lambda api_key: _FakeOpenAI(
                api_key=api_key,
                output={"decision": "approve", "confidence": "high"},  # invalid int
            ),
            _FakeOpenAIError,
        ),
    )

    with pytest.raises(openai_client.StructuredOutputParseError, match="did not match the expected schema"):
        openai_client.generate_structured(
            instructions="Return structured data.",
            input="Risk review input.",
            schema_model=DemoSchema,
        )

    events = _read_events(audit_path)
    assert [entry["event_type"] for entry in events] == ["LLM_CALL", "LLM_RESULT"]
    assert events[1]["status"] == "FAILED"
    assert events[1]["payload"]["error_type"] == "ValidationError"
