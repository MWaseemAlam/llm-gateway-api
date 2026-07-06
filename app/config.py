from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "LLM Gateway API"
    environment: str = "development"

    # Provider API keys (leave blank to disable a provider / use mock)
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    grok_api_key: str = ""

    # Provider fallback order, first that succeeds wins
    provider_priority: list[str] = ["anthropic", "openai", "grok", "mock"]

    # Redis (used for semantic cache + job queue in production)
    redis_url: str = "redis://localhost:6379/0"

    # Vector store
    embedding_dim: int = 384

    # Rate limiting / cost control
    max_tokens_per_request: int = 4096
    daily_token_budget_per_user: int = 200_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
