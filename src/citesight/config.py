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

    # LLM roles. Defaults to the latest Claude models.
    anthropic_api_key: str | None = None
    synth_model: str = "claude-sonnet-5"
    judge_model: str = "claude-opus-4-8"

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
    def has_llm(self) -> bool:
        return bool(self.anthropic_api_key)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
