from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    hivemind_provider: str = "openai"
    hivemind_model: str = "gpt-4o-mini"
    hivemind_temperature: float = 0.2
    hivemind_memory_enabled: bool = True
    hivemind_memory_path: str = ".hivemind/memory.jsonl"
    hivemind_memory_max_runs: int = 3


settings = Settings()
