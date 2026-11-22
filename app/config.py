from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AI Intelligence Radar"
    database_url: str = "sqlite:///./data/radar.db"
    sources_config: str = "configs/sources.yaml"
    # Hand-maintained domain -> owner map used to count independent publishers.
    # Missing file means every registrable domain is its own publisher.
    publishers_config: str = "configs/publishers.yaml"
    # Named per-user API tokens (viewer/admin). Missing file means only API_TOKEN works.
    users_config: str = "configs/users.yaml"
    dashboard_dir: str = "web"
    # Loopback by default: the API has no authentication, so exposing it is deliberate.
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    # Shared bearer token for every /api/v1 endpoint except /health. Empty means the API is
    # open to whoever can reach the socket, which is only safe on loopback. When set, it is
    # the operator (full-authority) token; see USERS_CONFIG for named lower-privilege tokens.
    api_token: str = ""
    # How often the SSE dashboard stream re-checks the database fingerprint. Runs also
    # happen in other processes (timers, CLI), so polling the DB is the cross-process
    # signal; this is the freshness cost of that choice.
    stream_poll_seconds: float = 5.0
    request_timeout: float = 20.0
    aihot_enabled: bool = True
    # Optional proxy for source traffic only (RSS/GitHub/Reddit/arXiv/HN):
    # e.g. http://127.0.0.1:7890 or socks5://127.0.0.1:1080 pointing at a local
    # proxy client. Empty (default) = direct connections. LLM/embedding endpoints
    # are never proxied.
    fetch_proxy: str = ""
    max_concurrency: int = 4
    llm_concurrency: int = 1
    min_relevance_score: float = 0.20
    ssrf_guard: bool = True
    # RSS transport: redirects are followed by hand so every hop can be revalidated;
    # this caps the chain. Requests to one host are spaced by this many seconds
    # (0 disables spacing), shared by all RSS fetches and their redirect hops.
    rss_max_redirects: int = 5
    rss_host_min_interval: float = 1.0
    event_link_days: int = 14
    # Title pass of event clustering. Adjacent releases ("v0.32.0" vs "v0.33.0") score
    # 0.85-0.95 here, so this threshold trades merge recall against false merges;
    # scripts/evaluate.py sweeps it against the labelled eval set.
    title_cluster_threshold: float = 0.78
    reanalyze_known_articles: bool = False
    # Stop before the analysis node and wait for a human decision. Off by default so the
    # timer keeps working unattended; when on, a paused run is resumed from the dashboard
    # (POST /runs/{id}/approval) or with `airadar resume <id> --approve`.
    require_approval: bool = False
    checkpoint_enabled: bool = True
    checkpoint_path: str = "data/checkpoints.db"
    brief_window_hours: int = 24
    brief_max_events: int = 15
    # Unverified leads are listed separately and never counted as brief events.
    # Capped so a social firehose cannot turn the brief into a link dump.
    brief_max_leads: int = 10
    brief_timezone: str = "UTC"
    schedule_interval_minutes: int = 360
    # Freshness watchdog: the dashboard flags the library as stale once the newest
    # successful run is older than this. Must sit above the schedule cadence (a
    # scheduled interval plus a slow run is a normal gap, not an outage).
    data_freshness_hours: float = 8.0
    # Machine-readable output of scripts/evaluate.py, shown by the dashboard's 评测 tab.
    eval_report_path: str = "eval/report.md.json"

    # Source health: after this many consecutive failures a source is skipped for
    # backoff_seconds, so a permanently unreachable feed stops costing a timeout each run.
    source_backoff_after_failures: int = 3
    source_backoff_seconds: int = 3600

    github_token: str = ""
    # Reddit app-only OAuth. Create a "script" app at
    # https://www.reddit.com/prefs/apps and set both values. With them empty,
    # the legacy public JSON endpoint remains available as a compatibility path.
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "linux:ai-intelligence-radar:0.1 (self-hosted digest)"

    # Semantic event linking (embedding model is usually served separately from the chat model).
    embedding_enabled: bool = False
    embedding_base_url: str = "http://127.0.0.1:11434/v1"
    embedding_api_key: str = "ollama"
    embedding_model: str = ""
    embedding_timeout: float = 30.0
    embedding_batch_size: int = 16
    semantic_auto_threshold: float = 0.98  # at or above: link without asking the model
    semantic_review_threshold: float = 0.65  # between review and auto: ask the model
    semantic_max_review_pairs: int = 30  # cap on model-verifier questions per run
    # Each semantic round lets a cluster take one partner, so linking a 3+ source story
    # needs another round. Rounds stop early once a round links nothing.
    semantic_link_max_rounds: int = 2
    # Event-history search uses sqlite-vec KNN when the extension loads; the JSON
    # event_vectors table remains the source of truth and the fallback scan.
    vector_index_enabled: bool = True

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

    @property
    def publishers_path(self) -> Path:
        path = Path(self.publishers_config)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parent.parent / path

    @property
    def users_path(self) -> Path:
        path = Path(self.users_config)
        if path.is_absolute():
            return path
        return Path(__file__).resolve().parent.parent / path

    @property
    def eval_report_file(self) -> Path:
        """Relative paths prefer the working directory, then the project root."""
        path = Path(self.eval_report_path)
        if path.is_absolute():
            return path
        working_copy = Path.cwd() / path
        if working_copy.exists():
            return working_copy
        return Path(__file__).resolve().parent.parent / path

    @property
    def dashboard_path(self) -> Path:
        """Static dashboard directory; checked against CWD first so containers work."""
        path = Path(self.dashboard_dir)
        if path.is_absolute():
            return path
        working_copy = Path.cwd() / path
        if working_copy.is_dir():
            return working_copy
        return Path(__file__).resolve().parent.parent / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
