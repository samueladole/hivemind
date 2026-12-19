from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from hivemind.config import settings


def get_chat_model(
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Create a configured chat model.

    Provider is selected via HIVEMIND_PROVIDER unless overridden. API keys are read from env/.env.
    """
    provider_name = (provider or settings.hivemind_provider).lower().strip()
    model_name = model or settings.hivemind_model
    temp = settings.hivemind_temperature if temperature is None else temperature

    if provider_name == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to your environment or .env file."
            )
        return ChatOpenAI(
            model=model_name,
            temperature=temp,
            api_key=settings.openai_api_key,
        )

    if provider_name == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your environment or .env file."
            )
        return ChatAnthropic(
            model=model_name,
            temperature=temp,
            api_key=settings.anthropic_api_key,
        )

    raise ValueError(
        f"Unsupported HIVEMIND_PROVIDER '{provider_name}'. "
        "Supported providers: openai, anthropic."
    )
