"""Risk agent stub implementation."""

from typing import Any, Mapping

from app.agents.base import Agent
from app.models.contracts import AgentResult


HIGH_RISK_KEYWORDS: tuple[str, ...] = ("transfer", "wire", "delete", "shutdown", "production")
MEDIUM_RISK_KEYWORDS: tuple[str, ...] = ("refund", "invoice", "billing", "account", "credential")


def assess_risk(text: str) -> tuple[str, list[str]]:
    """Assign deterministic risk level and return matched keywords."""
    normalized = text.lower()
    high_matches = [keyword for keyword in HIGH_RISK_KEYWORDS if keyword in normalized]
    if high_matches:
        return "high", high_matches

    medium_matches = [keyword for keyword in MEDIUM_RISK_KEYWORDS if keyword in normalized]
    if medium_matches:
        return "medium", medium_matches

    return "low", []


class RiskAgent(Agent):
    """Risk stub that returns low/medium/high based on keyword heuristics."""

    name = "risk_agent"

    def run(self, text: str, context: Mapping[str, Any]) -> AgentResult:
        risk_level, matched_keywords = assess_risk(text)
        return AgentResult(
            agent=self.name,
            output={
                "risk_reason": "keyword risk heuristic",
                "matched_keywords": matched_keywords,
                "intent": str(context.get("intent", "general_request")),
            },
            citations=[],
            risk=risk_level,
        )
