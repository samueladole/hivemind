from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from hivemind.prompts import REVIEWER_PROMPT

from .base import BaseAgent


class ReviewerAgent(BaseAgent):
    def __init__(self, model: BaseChatModel, tools=None):
        super().__init__(name="reviewer", system_prompt=REVIEWER_PROMPT, model=model, tools=tools)

    def review(
        self,
        request: str,
        outputs: dict[str, str],
        final_instruction: str,
        *,
        context: str | None = None,
    ) -> str:
        sections = [f"## {name.title()}\n{content}" for name, content in outputs.items() if content]
        specialist_context = "\n\n".join(sections) if sections else "(no specialist output)"
        instruction = (
            f"Original user request:\n{request}\n\n"
            f"Reviewer instruction:\n{final_instruction}\n\n"
            f"Specialist outputs:\n{specialist_context}"
        )
        if context:
            instruction += f"\n\nAdditional context:\n{context}"
        return self.run(instruction)
