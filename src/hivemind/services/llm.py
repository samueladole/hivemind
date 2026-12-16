from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from hivemind.config import settings


def get_chat_model(*, temperature: float | None = None) -> BaseChatModel:
    """Create the configured chat model.

    Provider is selected via HIVEMIND_PROVIDER. API keys are read from env/.env.
    """
    provider = settings.hivemind_provider.lower().strip()
    temp = settings.hivemind_temperature if temperature is None else temperature

    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your environment or .env file."
            )
        return ChatOpenAI(
            model=settings.hivemind_model,
            temperature=temp,
            api_key=settings.openai_api_key,
        )

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your environment or .env file."
            )
        return ChatAnthropic(
            model=settings.hivemind_model,
            temperature=temp,
            api_key=settings.anthropic_api_key,
        )

    raise ValueError(
        f"Unsupported HIVEMIND_PROVIDER '{settings.hivemind_provider}'. "
        "Supported providers: openai, anthropic."
    )
