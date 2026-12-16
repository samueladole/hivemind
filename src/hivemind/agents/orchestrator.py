from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from hivemind.prompts import ORCHESTRATOR_PROMPT
from hivemind.schema import AgentTask, OrchestratorPlan

from .base import BaseAgent


class OrchestratorAgent(BaseAgent):
    def __init__(self, model: BaseChatModel):
        super().__init__(name="orchestrator", system_prompt=ORCHESTRATOR_PROMPT, model=model)

    def plan(self, request: str) -> OrchestratorPlan:
        """Return a structured delegation plan for the request."""
        planner = self.model.with_structured_output(OrchestratorPlan)
        result = planner.invoke(
            [
                ("system", self.system_prompt),
                ("human", request),
            ]
        )
        if isinstance(result, OrchestratorPlan):
            plan = result
        else:
            plan = OrchestratorPlan.model_validate(result)

        # Defensive fallback: ensure at least one task exists.
        if not plan.tasks:
            plan.tasks = [AgentTask(agent="research", instruction=request)]
        return plan
