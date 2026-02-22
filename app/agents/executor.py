"""Executor agent with controlled tool invocation via ToolGateway."""

from typing import Any, Mapping

from app.agents.base import Agent
from app.models.contracts import ActionRequest, AgentResult
from app.tools.gateway import ToolExecution, ToolGateway


class ExecutorAgent(Agent):
    """Executor agent is the only component permitted to invoke tools."""

    name = "executor_agent"

    def __init__(self, tool_gateway: ToolGateway | None = None) -> None:
        self._tool_gateway = tool_gateway or ToolGateway()

    def run(self, text: str, context: Mapping[str, Any]) -> AgentResult:
        action = self._build_action(text, context)
        should_execute = bool(context.get("execute_actions", False))
        if not should_execute:
            return AgentResult(
                agent=self.name,
                output={
                    "execution_mode": "proposal_only",
                    "proposed_actions": [action.model_dump(mode="json")],
                    "executed_actions": [],
                    "tool_events": [],
                },
                citations=[],
                risk=None,
            )

        execution = self._tool_gateway.execute(action)
        tool_events = self._serialize_tool_events(execution)
        return AgentResult(
            agent=self.name,
            output={
                "execution_mode": "controlled_gateway",
                "proposed_actions": [action.model_dump(mode="json")],
                "executed_actions": [action.model_dump(mode="json")] if execution.success else [],
                "tool_events": tool_events,
            },
            citations=[],
            risk=None,
        )

    def execute_proposed_actions(self, actions: list[ActionRequest]) -> AgentResult:
        """Execute previously proposed actions using the controlled gateway."""
        executed_actions: list[ActionRequest] = []
        tool_events: list[dict[str, Any]] = []
        for action in actions:
            execution = self._tool_gateway.execute(action)
            tool_events.extend(self._serialize_tool_events(execution))
            if execution.success:
                executed_actions.append(action)
        return AgentResult(
            agent=self.name,
            output={
                "execution_mode": "approved_execute",
                "proposed_actions": [action.model_dump(mode="json") for action in actions],
                "executed_actions": [action.model_dump(mode="json") for action in executed_actions],
                "tool_events": tool_events,
            },
            citations=[],
            risk=None,
        )

    def _build_action(self, text: str, context: Mapping[str, Any]) -> ActionRequest:
        summary = text.strip()[:160] or "No summary provided"
        risk = str(context.get("risk", "low"))
        priority = "high" if risk == "high" else ("medium" if risk == "medium" else "low")
        return ActionRequest(
            tool="create_ticket",
            payload={
                "request_id": str(context.get("request_id", "")),
                "trace_id": str(context.get("trace_id", "")),
                "summary": summary,
                "priority": priority,
                "user_id": context.get("user_id"),
            },
        )

    @staticmethod
    def _serialize_tool_events(execution: ToolExecution) -> list[dict[str, Any]]:
        return [
            {
                "tool": execution.tool,
                "input": execution.input_payload,
                "result": execution.result_payload,
                "success": execution.success,
            },
        ]
