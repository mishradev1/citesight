from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment / .env (prefix ``CITESIGHT_``)."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CITESIGHT_", extra="ignore")

    # SEC EDGAR requires a descriptive User-Agent, e.g. "Your Name your-email@example.com".
    sec_user_agent: str = Field(default="CiteSight/0.1 (set CITESIGHT_SEC_USER_AGENT)")
    sec_request_delay_s: float = 0.2  # polite throttle; SEC's ceiling is 10 req/s

    # LLM provider + roles. Defaults to Gemini (free tier via Google AI Studio).
    llm_provider: str = "gemini"  # gemini | anthropic | stub
    google_api_key: str | None = None
    anthropic_api_key: str | None = None
    synth_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-flash"

    # storage / infra
    data_dir: Path = Path("data")
    qdrant_url: str | None = None
    database_url: str | None = None

    # visual retrieval (ColPali + Qdrant). Off by default; needs the ml/stores extras.
    enable_visual: bool = False
    visual_model: str = "vidore/colqwen2-v1.0"
    visual_dim: int = 128
    qdrant_collection: str = "citesight_pages"

    # retrieval / agent
    top_k: int = 8
    max_verify_attempts: int = 2

    @property
    def active_provider(self) -> str:
        """The provider we can actually call, given which keys are set."""
        provider = self.llm_provider.lower()
        if provider == "gemini" and self.google_api_key:
            return "gemini"
        if provider == "anthropic" and self.anthropic_api_key:
            return "anthropic"
        return "stub"

    @property
    def has_llm(self) -> bool:
        return self.active_provider != "stub"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
