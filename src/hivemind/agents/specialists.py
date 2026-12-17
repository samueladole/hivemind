from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from hivemind.prompts import ANALYSIS_PROMPT, CODING_PROMPT, RESEARCH_PROMPT

from .base import BaseAgent


class ResearchAgent(BaseAgent):
    def __init__(self, model: BaseChatModel, tools=None):
        super().__init__(name="research", system_prompt=RESEARCH_PROMPT, model=model, tools=tools)


class CodingAgent(BaseAgent):
    def __init__(self, model: BaseChatModel, tools=None):
        super().__init__(name="coding", system_prompt=CODING_PROMPT, model=model, tools=tools)


class AnalysisAgent(BaseAgent):
    def __init__(self, model: BaseChatModel, tools=None):
        super().__init__(name="analysis", system_prompt=ANALYSIS_PROMPT, model=model, tools=tools)
