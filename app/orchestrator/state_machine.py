"""Deterministic request orchestration via explicit state transitions."""

from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import UUID

from app.agents import ExecutorAgent, PolicyAgent, RiskAgent
from app.agents.risk import HIGH_RISK_KEYWORDS
from app.core.framework import FrameworkConfig
from app.core.guardrails import (
    requires_approval_for_high_risk,
    requires_escalation_for_missing_compliance_citations,
)
from app.models.contracts import ActionRequest, DecisionPacket, UserRequest
from app.tools.gateway import ToolGateway


SUPPORT_KEYWORDS: tuple[str, ...] = ("refund", "return", "invoice", "billing", "chargeback")
CONTENT_KEYWORDS: tuple[str, ...] = ("summarize", "summary", "draft", "write", "explain")


class State(str, Enum):
    """Deterministic states used by the request orchestrator."""

    INTAKE = "INTAKE"
    CLASSIFY = "CLASSIFY"
    POLICY = "POLICY"
    RISK = "RISK"
    PLAN = "PLAN"
    FINAL = "FINAL"


@dataclass(frozen=True)
class StateTransition:
    """One deterministic state transition with reasoning."""

    from_state: State
    to_state: State
    reason: str


def classify_intent(text: str) -> str:
    """Classify a request intent using deterministic keyword rules."""
    normalized = text.lower()
    if any(keyword in normalized for keyword in HIGH_RISK_KEYWORDS):
        return "sensitive_operation"
    if any(keyword in normalized for keyword in SUPPORT_KEYWORDS):
        return "support_request"
    if any(keyword in normalized for keyword in CONTENT_KEYWORDS):
        return "content_request"
    return "general_request"


def handle_request(
    user_request: UserRequest,
    request_id: UUID,
    trace_id: UUID,
    policy_dir: str = "./data/policies",
    tool_idempotency_path: str = "./state/tool_gateway/tickets.json",
    framework_config: FrameworkConfig | None = None,
) -> tuple[DecisionPacket, list[StateTransition]]:
    """Run deterministic orchestration and return packet plus state transitions."""
    config = framework_config or FrameworkConfig()
    intent = classify_intent(user_request.text)
    context: dict[str, Any] = {
        "intent": intent,
        "request_id": str(request_id),
        "trace_id": str(trace_id),
        "policy_dir": policy_dir,
        "user_id": user_request.user_id,
    }

    results = []
    if config.is_agent_enabled("policy_agent"):
        policy_result = PolicyAgent().run(user_request.text, context)
        results.append(policy_result)
    else:
        policy_result = None

    if config.is_agent_enabled("risk_agent"):
        risk_result = RiskAgent().run(user_request.text, context)
        results.append(risk_result)
        risk_level = risk_result.risk
    else:
        risk_result = None
        risk_level = None

    citations_available = bool(policy_result and policy_result.citations)
    risky_request = risk_level in {"medium", "high"}
    missing_evidence_for_risky = risky_request and not citations_available
    missing_compliance_citations = requires_escalation_for_missing_compliance_citations(
        user_request.text,
        citations_available=citations_available,
    )
    risk_agent_disabled = not config.is_agent_enabled("risk_agent")
    approval_required = (
        requires_approval_for_high_risk(risk_level)
        or missing_evidence_for_risky
        or missing_compliance_citations
        or risk_agent_disabled
    )

    context["risk"] = risk_level or "unknown"
    context["approval_required"] = approval_required
    context["execute_actions"] = not approval_required
    if config.is_agent_enabled("executor_agent"):
        executor_result = ExecutorAgent(
            tool_gateway=ToolGateway(
                idempotency_path=tool_idempotency_path,
                allow_list=config.tool_allow_list,
            ),
        ).run(user_request.text, context)
        results.append(executor_result)
        executed_actions = [
            ActionRequest.model_validate(action)
            for action in executor_result.output.get("executed_actions", [])
        ]
    else:
        executor_result = None
        executed_actions = []

    if risk_agent_disabled:
        risk_reason = "risk_agent disabled by framework config; escalated for manual approval"
    elif missing_compliance_citations:
        risk_reason = "compliance claim missing citations; refused unsafe assurance and escalated"
    elif missing_evidence_for_risky:
        risk_reason = "risky request missing policy evidence; escalated for manual approval"
    elif approval_required:
        risk_reason = "high-risk keyword detected; manual approval required"
    else:
        risk_reason = "risk acceptable with available policy evidence; auto-execution allowed"

    transitions = [
        StateTransition(
            from_state=State.INTAKE,
            to_state=State.CLASSIFY,
            reason="deterministic keyword intent classification",
        ),
        StateTransition(
            from_state=State.CLASSIFY,
            to_state=State.POLICY,
            reason=f"classified intent as {intent}",
        ),
        StateTransition(
            from_state=State.POLICY,
            to_state=State.RISK,
            reason="policy checks completed",
        ),
        StateTransition(
            from_state=State.RISK,
            to_state=State.PLAN,
            reason=risk_reason,
        ),
        StateTransition(
            from_state=State.PLAN,
            to_state=State.FINAL,
            reason="execution plan assembled and packet finalized",
        ),
    ]

    packet = DecisionPacket(
        request_id=request_id,
        trace_id=trace_id,
        intent=intent,
        results=results,
        plan=[
            "classify intent",
            "run enabled agents from framework config",
            "prepare final response packet",
        ],
        approval_required=approval_required,
        executed_actions=executed_actions,
        final_answer=(
            "Risk agent is disabled by framework configuration; request requires manual approval."
            if risk_agent_disabled
            else (
            "Refused to assert compliance without supporting citations; escalated for manual approval."
            if missing_compliance_citations
            else (
                "Risky request lacks supporting policy evidence; escalated for manual approval."
                if missing_evidence_for_risky
                else (
                    "Request requires manual approval before execution."
                    if approval_required
                    else (
                        "Request executed successfully via controlled tool gateway."
                        if executed_actions
                        else (
                            "Request approved but no actions executed due framework tool policy."
                            if config.is_agent_enabled("executor_agent")
                            else "Executor agent is disabled by framework configuration; no actions executed."
                        )
                    )
                )
            )
        )),
    )
    return packet, transitions
