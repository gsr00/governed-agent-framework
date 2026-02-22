"""Base interface for all agents."""

from abc import ABC, abstractmethod
from typing import Any, Mapping

from app.models.contracts import AgentResult


class Agent(ABC):
    """Common interface that all agents must implement."""

    name: str

    @abstractmethod
    def run(self, text: str, context: Mapping[str, Any]) -> AgentResult:
        """Process input text and return a standardized agent result."""
