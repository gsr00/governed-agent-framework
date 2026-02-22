"""Policy agent with grounded LLM reasoning over retrieved evidence."""

from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.agents.base import Agent
from app.agents.risk import assess_risk
from app.core.audit import Actor
from app.llm import (
    MissingOpenAIAPIKeyError,
    OpenAIIntegrationError,
    StructuredOutputParseError,
    generate_structured,
    llm_audit_context,
)
from app.models.contracts import AgentResult
from app.rag import LocalPolicyRetriever, RetrievedChunk


class PolicyReasoningSchema(BaseModel):
    """Structured policy reasoning output returned by the LLM layer."""

    model_config = ConfigDict(extra="forbid")

    decision: str
    rationale: str
    controls: list[str] = Field(default_factory=list)


class PolicyAgent(Agent):
    """Grounded policy agent that requires evidence for risky requests."""

    name = "policy_agent"

    def __init__(
        self,
        retriever: LocalPolicyRetriever | None = None,
        structured_generator: Callable[[str, str, object], dict[str, Any]] = generate_structured,
    ) -> None:
        self._retriever = retriever
        self._structured_generator = structured_generator

    @staticmethod
    def _match_metadata(matches: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": match.citation.doc_id,
                "chunk_id": match.citation.chunk_id,
                "score": match.score,
            }
            for match in matches
        ]

    @staticmethod
    def _evidence_snippets(matches: list[RetrievedChunk]) -> str:
        if not matches:
            return "No policy evidence retrieved."
        return "\n".join(
            [
                (
                    f"- [{match.citation.doc_id}:{match.citation.chunk_id}] "
                    f"(score={match.score}) {match.snippet}"
                )
                for match in matches
            ]
        )

    def run(self, text: str, context: Mapping[str, Any]) -> AgentResult:
        intent = str(context.get("intent", "general_request"))
        policy_dir = str(context.get("policy_dir", "./data/policies"))
        retriever = self._retriever or LocalPolicyRetriever(policy_dir=policy_dir)
        matches = retriever.retrieve(text, top_k=3)
        citations = [match.citation for match in matches]
        risk_level, _ = assess_risk(text)
        risky_request = risk_level in {"medium", "high"}

        if risky_request and not matches:
            return AgentResult(
                agent=self.name,
                output={
                    "mode": "llm_grounded_refusal",
                    "intent": intent,
                    "policy_decision": "escalate",
                    "policy_rationale": "Risky request has no supporting policy evidence.",
                    "controls": ["manual_approval_required", "collect_policy_evidence"],
                    "evidence_found": False,
                    "match_count": 0,
                    "matches": [],
                    "risk_level": risk_level,
                },
                citations=[],
                risk=None,
            )

        instructions = (
            "You are a policy analyst. Use only provided evidence. "
            "Return JSON with decision, rationale, and controls. "
            "If evidence is weak, choose decision='escalate'."
        )
        llm_input = (
            f"Request: {text}\n"
            f"Intent: {intent}\n"
            f"Risk level: {risk_level}\n"
            f"Evidence snippets:\n{self._evidence_snippets(matches)}"
        )

        mode = "llm_grounded"
        llm_error: str | None = None
        try:
            with llm_audit_context(
                trace_id=context.get("trace_id"),
                request_id=context.get("request_id"),
                actor=Actor.POLICY_AGENT,
            ):
                structured = self._structured_generator(instructions, llm_input, PolicyReasoningSchema)
            validated = PolicyReasoningSchema.model_validate(structured)
        except (MissingOpenAIAPIKeyError, OpenAIIntegrationError, StructuredOutputParseError) as exc:
            mode = "deterministic_fallback"
            llm_error = type(exc).__name__
            validated = PolicyReasoningSchema(
                decision="review" if matches else "escalate",
                rationale=(
                    "LLM unavailable; fallback policy reasoning used with available evidence."
                    if matches
                    else "LLM unavailable and no evidence retrieved; escalation required."
                ),
                controls=["manual_review"],
            )

        output: dict[str, Any] = {
            "mode": mode,
            "intent": intent,
            "policy_decision": validated.decision,
            "policy_rationale": validated.rationale,
            "controls": validated.controls,
            "evidence_found": bool(matches),
            "match_count": len(matches),
            "matches": self._match_metadata(matches),
            "risk_level": risk_level,
        }
        if llm_error is not None:
            output["llm_error"] = llm_error

        return AgentResult(
            agent=self.name,
            output=output,
            citations=citations,
            risk=None,
        )
