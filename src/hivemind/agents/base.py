from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


class BaseAgent:
    """Minimal agent wrapper around a chat model and a system prompt."""

    def __init__(self, name: str, system_prompt: str, model: BaseChatModel):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model

    def run(self, instruction: str, *, context: str | None = None) -> str:
        content = instruction if not context else f"{instruction}\n\nContext:\n{context}"
        response = self.model.invoke(
            [SystemMessage(content=self.system_prompt), HumanMessage(content=content)]
        )
        text = response.content
        if isinstance(text, list):
            # normalize provider content blocks
            parts = []
            for item in text:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "\n".join(parts).strip()
        return str(text).strip()
