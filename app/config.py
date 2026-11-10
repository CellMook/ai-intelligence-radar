from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Intelligence Radar"
    database_url: str = "sqlite:///./data/radar.db"
    sources_config: str = "configs/sources.yaml"
    request_timeout: float = 20.0
    max_concurrency: int = 4
    llm_concurrency: int = 1
    min_relevance_score: float = 0.20
    ssrf_guard: bool = True
    event_link_days: int = 14
    reanalyze_known_articles: bool = False
    brief_window_hours: int = 24
    brief_max_events: int = 15
    brief_timezone: str = "UTC"
    schedule_interval_minutes: int = 360

    github_token: str = ""

    llm_enabled: bool = False
    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_api_key: str = "local"
    llm_model: str = "YOUR_DEPLOYED_QWEN_MODEL_ID"
    llm_timeout: float = 90.0
    llm_max_tokens: int = 1024

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def sources_path(self) -> Path:
        path = Path(self.sources_config)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parent.parent / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
