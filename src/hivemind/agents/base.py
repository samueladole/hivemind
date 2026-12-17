from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage


class BaseAgent:
    """Minimal agent wrapper around a chat model and a system prompt."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: BaseChatModel,
        tools: list[Any] | None = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.tools = tools or []
        self._tools_by_name = {getattr(t, "name", str(i)): t for i, t in enumerate(self.tools)}

    def _invoke_model(self, messages: list[Any]):
        model = self.model
        if self.tools and hasattr(model, "bind_tools"):
            model = model.bind_tools(self.tools)
        return model.invoke(messages)

    def run(self, instruction: str, *, context: str | None = None) -> str:
        content = instruction if not context else f"{instruction}\n\nContext:\n{context}"
        messages: list[Any] = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=content),
        ]

        # Minimal tool-calling loop for tool-capable models.
        for _ in range(5):
            response = self._invoke_model(messages)
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls or not self.tools:
                return self._normalize_content(getattr(response, "content", response))

            messages.append(response)
            for call in tool_calls:
                name = call.get("name") if isinstance(call, dict) else getattr(call, "name", "")
                args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {})
                call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
                tool = self._tools_by_name.get(name)
                if tool is None:
                    result = f"Error: unknown tool '{name}'"
                else:
                    try:
                        result = tool.invoke(args)
                    except Exception as exc:
                        result = f"Error running tool '{name}': {exc}"
                messages.append(ToolMessage(content=str(result), tool_call_id=call_id or name))

        # Fallback: return last response content if loop exhausted.
        return self._normalize_content(getattr(response, "content", ""))

    @staticmethod
    def _normalize_content(text: Any) -> str:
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
