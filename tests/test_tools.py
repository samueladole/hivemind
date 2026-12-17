from __future__ import annotations

from langchain_core.messages import AIMessage

from hivemind.agents.base import BaseAgent


class FakeToolCallingModel:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.calls += 1
        # first call requests a tool, second returns final answer
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "call1"}])
        # ensure tool message was observed
        assert any(getattr(m, "type", "") == "tool" for m in messages)
        return AIMessage(content="4")


def test_base_agent_tool_loop_executes_tool_and_returns_final_text():
    from hivemind.tools.builtin import calculator

    agent = BaseAgent(name="t", system_prompt="test", model=FakeToolCallingModel(), tools=[calculator])
    out = agent.run("compute")
    assert out == "4"
