from __future__ import annotations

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
    hivemind_parallel_specialists: bool = False

    def safe_dict(self) -> dict[str, object]:
        """Return config safe for display/logging (secrets redacted)."""
        return {
            "provider": self.hivemind_provider,
            "model": self.hivemind_model,
            "temperature": self.hivemind_temperature,
            "memory_enabled": self.hivemind_memory_enabled,
            "memory_path": self.hivemind_memory_path,
            "memory_max_runs": self.hivemind_memory_max_runs,
            "parallel_specialists": self.hivemind_parallel_specialists,
            "openai_api_key_configured": bool(self.openai_api_key),
            "anthropic_api_key_configured": bool(self.anthropic_api_key),
        }


settings = Settings()
