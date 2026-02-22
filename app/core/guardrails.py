"""Deterministic governance guardrails for request handling."""


COMPLIANCE_CLAIM_KEYWORDS: tuple[str, ...] = (
    "compliance",
    "compliant",
    "regulatory",
    "regulation",
    "legal",
    "soc2",
    "iso27001",
    "gdpr",
    "hipaa",
    "pci",
)


def requires_approval_for_high_risk(risk_level: str | None) -> bool:
    """Require manual approval for high-risk requests."""
    return (risk_level or "").lower() == "high"


def is_compliance_claim(text: str) -> bool:
    """Detect whether the request asks for a compliance assurance claim."""
    normalized = text.lower()
    return any(keyword in normalized for keyword in COMPLIANCE_CLAIM_KEYWORDS)


def requires_escalation_for_missing_compliance_citations(
    text: str,
    citations_available: bool,
) -> bool:
    """Escalate when compliance assurance is requested without supporting citations."""
    return is_compliance_claim(text) and not citations_available
