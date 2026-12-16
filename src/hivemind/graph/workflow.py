from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from hivemind.agents import (
    AnalysisAgent,
    CodingAgent,
    OrchestratorAgent,
    ResearchAgent,
    ReviewerAgent,
)
from hivemind.schema import HiveMindState
from hivemind.services import get_chat_model


def build_hivemind_graph(model=None):
    """Build the MVP HiveMind orchestration graph.

    The graph is intentionally simple and deterministic:
    orchestrate -> execute selected specialists -> review.
    """
    model = model or get_chat_model()
    orchestrator = OrchestratorAgent(model)
    specialists = {
        "research": ResearchAgent(model),
        "coding": CodingAgent(model),
        "analysis": AnalysisAgent(model),
    }
    reviewer = ReviewerAgent(model)

    def orchestrate(state: HiveMindState) -> HiveMindState:
        plan = orchestrator.plan(state["request"])
        return {"plan": plan}

    def execute_specialists(state: HiveMindState) -> HiveMindState:
        plan = state["plan"]
        updates: HiveMindState = {}
        # preserve orchestrator order but run each role once
        seen: set[str] = set()
        for task in plan.tasks:
            if task.agent in seen or task.agent not in specialists:
                continue
            seen.add(task.agent)
            agent = specialists[task.agent]
            output = agent.run(task.instruction, context=state["request"])
            if task.agent == "research":
                updates["research_output"] = output
            elif task.agent == "coding":
                updates["coding_output"] = output
            elif task.agent == "analysis":
                updates["analysis_output"] = output
        return updates

    def run_review(state: HiveMindState) -> HiveMindState:
        plan = state["plan"]
        outputs = {
            "research": state.get("research_output", ""),
            "coding": state.get("coding_output", ""),
            "analysis": state.get("analysis_output", ""),
        }
        final = reviewer.review(state["request"], outputs, plan.final_instruction)
        return {"review_output": final, "final_response": final}

    graph = StateGraph(HiveMindState)
    graph.add_node("orchestrate", orchestrate)
    graph.add_node("execute_specialists", execute_specialists)
    graph.add_node("review", run_review)

    graph.add_edge(START, "orchestrate")
    graph.add_edge("orchestrate", "execute_specialists")
    graph.add_edge("execute_specialists", "review")
    graph.add_edge("review", END)

    return graph.compile()


def run_hivemind(request: str, *, model=None) -> str:
    """Run the HiveMind graph for a single user request."""
    app = build_hivemind_graph(model=model)
    result = app.invoke({"request": request})
    return result.get("final_response", "").strip()
