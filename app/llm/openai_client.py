"""Dedicated OpenAI structured-output integration layer."""

from contextlib import contextmanager
from contextvars import ContextVar
from os import getenv
from typing import Any, Iterator
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from app.core.audit import Actor, AuditEvent, EventType, Severity, Status, write_audit_event
from app.core.config import get_settings


DEFAULT_RESPONSES_MODEL = "gpt-4.1-mini"
_TRACE_ID_CONTEXT: ContextVar[UUID | None] = ContextVar("llm_trace_id", default=None)
_REQUEST_ID_CONTEXT: ContextVar[UUID | None] = ContextVar("llm_request_id", default=None)
_ACTOR_CONTEXT: ContextVar[Actor] = ContextVar("llm_actor", default=Actor.ORCHESTRATOR)


class OpenAIIntegrationError(RuntimeError):
    """Base error type for OpenAI integration failures."""


class MissingOpenAIAPIKeyError(OpenAIIntegrationError):
    """Raised when OPENAI_API_KEY is not configured."""


class StructuredOutputParseError(OpenAIIntegrationError):
    """Raised when structured JSON output cannot be validated."""


def _parse_uuid(value: object) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            return UUID(value)
        except ValueError:
            return None
    return None


@contextmanager
def llm_audit_context(
    trace_id: object,
    request_id: object,
    actor: Actor = Actor.ORCHESTRATOR,
) -> Iterator[None]:
    """Attach lifecycle identifiers so LLM audit rows map to request lifecycle."""
    trace_token = _TRACE_ID_CONTEXT.set(_parse_uuid(trace_id))
    request_token = _REQUEST_ID_CONTEXT.set(_parse_uuid(request_id))
    actor_token = _ACTOR_CONTEXT.set(actor)
    try:
        yield
    finally:
        _TRACE_ID_CONTEXT.reset(trace_token)
        _REQUEST_ID_CONTEXT.reset(request_token)
        _ACTOR_CONTEXT.reset(actor_token)


def _load_openai_sdk() -> tuple[type[Any], type[BaseException]]:
    """Load OpenAI SDK types lazily so local tests can mock this module."""
    try:
        from openai import OpenAI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise OpenAIIntegrationError(
            "OpenAI SDK is not installed. Install dependencies with `pip install -e .[dev]`."
        ) from exc
    try:
        from openai import OpenAIError  # type: ignore[import-not-found]
    except ImportError:
        OpenAIError = Exception
    return OpenAI, OpenAIError


def _resolve_schema_class(schema_model: object) -> type[BaseModel]:
    """Resolve schema class from either a model class or instance."""
    if isinstance(schema_model, BaseModel):
        return type(schema_model)
    if isinstance(schema_model, type) and issubclass(schema_model, BaseModel):
        return schema_model
    raise TypeError("schema_model must be a Pydantic BaseModel class or instance.")


def _audit(
    *,
    event_type: EventType,
    status: Status,
    severity: Severity,
    trace_id: Any,
    request_id: Any,
    payload: dict[str, Any],
) -> None:
    """Write metadata-only audit entries for LLM lifecycle events."""
    settings = get_settings()
    write_audit_event(
        AuditEvent(
            trace_id=trace_id,
            request_id=request_id,
            event_type=event_type,
            severity=severity,
            actor=_ACTOR_CONTEXT.get(),
            status=status,
            payload=payload,
        ),
        settings.audit_log_path,
    )


def generate_structured(instructions: str, input: str, schema_model: BaseModel) -> dict[str, Any]:
    """Generate schema-conformant structured output via OpenAI Responses API."""
    schema_class = _resolve_schema_class(schema_model)
    trace_id = _TRACE_ID_CONTEXT.get() or uuid4()
    request_id = _REQUEST_ID_CONTEXT.get() or uuid4()
    model_name = getenv("OPENAI_RESPONSES_MODEL", DEFAULT_RESPONSES_MODEL)
    api_key = getenv("OPENAI_API_KEY")

    _audit(
        event_type=EventType.LLM_CALL,
        status=Status.OK,
        severity=Severity.INFO,
        trace_id=trace_id,
        request_id=request_id,
        payload={
            "provider": "openai",
            "model": model_name,
            "schema": schema_class.__name__,
            "instructions_length": len(instructions),
            "input_length": len(input),
        },
    )

    if not api_key:
        _audit(
            event_type=EventType.LLM_RESULT,
            status=Status.FAILED,
            severity=Severity.ERROR,
            trace_id=trace_id,
            request_id=request_id,
            payload={
                "provider": "openai",
                "model": model_name,
                "schema": schema_class.__name__,
                "error_type": "MissingOpenAIAPIKeyError",
            },
        )
        raise MissingOpenAIAPIKeyError(
            "OPENAI_API_KEY is missing. Set it in the environment before calling generate_structured()."
        )

    OpenAI, openai_error_type = _load_openai_sdk()
    client = OpenAI(api_key=api_key)

    try:
        response = client.responses.parse(
            model=model_name,
            instructions=instructions,
            input=input,
            text_format=schema_class,
        )
    except openai_error_type as exc:
        _audit(
            event_type=EventType.LLM_RESULT,
            status=Status.FAILED,
            severity=Severity.ERROR,
            trace_id=trace_id,
            request_id=request_id,
            payload={
                "provider": "openai",
                "model": model_name,
                "schema": schema_class.__name__,
                "error_type": type(exc).__name__,
            },
        )
        raise OpenAIIntegrationError("OpenAI Responses API call failed.") from exc
    except Exception as exc:
        _audit(
            event_type=EventType.LLM_RESULT,
            status=Status.FAILED,
            severity=Severity.ERROR,
            trace_id=trace_id,
            request_id=request_id,
            payload={
                "provider": "openai",
                "model": model_name,
                "schema": schema_class.__name__,
                "error_type": type(exc).__name__,
            },
        )
        raise StructuredOutputParseError(
            "Failed to parse structured JSON from OpenAI response."
        ) from exc

    parsed_output = getattr(response, "output_parsed", None)
    if parsed_output is None:
        _audit(
            event_type=EventType.LLM_RESULT,
            status=Status.FAILED,
            severity=Severity.ERROR,
            trace_id=trace_id,
            request_id=request_id,
            payload={
                "provider": "openai",
                "model": model_name,
                "schema": schema_class.__name__,
                "error_type": "MissingParsedOutput",
            },
        )
        raise StructuredOutputParseError("OpenAI response missing parsed structured output.")

    try:
        if isinstance(parsed_output, BaseModel):
            validated = schema_class.model_validate(parsed_output.model_dump())
        else:
            validated = schema_class.model_validate(parsed_output)
    except ValidationError as exc:
        _audit(
            event_type=EventType.LLM_RESULT,
            status=Status.FAILED,
            severity=Severity.ERROR,
            trace_id=trace_id,
            request_id=request_id,
            payload={
                "provider": "openai",
                "model": model_name,
                "schema": schema_class.__name__,
                "error_type": type(exc).__name__,
            },
        )
        raise StructuredOutputParseError(
            "OpenAI structured output did not match the expected schema."
        ) from exc

    result = validated.model_dump(mode="json")
    _audit(
        event_type=EventType.LLM_RESULT,
        status=Status.OK,
        severity=Severity.INFO,
        trace_id=trace_id,
        request_id=request_id,
        payload={
            "provider": "openai",
            "model": model_name,
            "schema": schema_class.__name__,
            "output_keys": sorted(result.keys()),
            "response_id": str(getattr(response, "id", "unknown")),
        },
    )
    return result
