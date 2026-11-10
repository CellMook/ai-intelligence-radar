# AI Intelligence Radar

A local-first technology intelligence pipeline built with **LangGraph**, SQLite, FastAPI, and an optional OpenAI-compatible local model endpoint (for example, Qwen served by vLLM, llama.cpp, or Ollama).

> Version 0.1 is an executable starter, not a production-ready crawler. Source adapters are intentionally small and should be extended with per-source rate limits, robots/terms checks, stronger URL safety, and source-specific tests before exposing the service to untrusted users.

## What works in this starter

- RSS and Hacker News Algolia collection, with source-level failure isolation.
- URL canonicalization, tracking-parameter removal, and per-article rejection of malformed URLs.
- Rule-based relevance pre-filtering with word-boundary keyword matching.
- Optional Qwen analysis through an OpenAI-compatible API; previously analyzed articles reuse stored results instead of re-calling the model (`REANALYZE_KNOWN_ARTICLES=false` by default).
- Title-based event clustering with independent publisher-domain counting.
- Cross-run event continuity: clusters that share article IDs with a stored event (within `EVENT_LINK_DAYS`) reuse its ID and accumulate article IDs, domains, and first/last-seen timestamps.
- Basic SSRF guard for configured feed URLs (scheme allow-list plus public-address check before the request).
- SQLite persistence for articles, events, and runs.
- FastAPI endpoints for health, articles, events, and triggering a run.
- Pytest coverage for URL normalization, filtering, clustering, the URL guard, and an offline end-to-end graph run with two consecutive runs.

## Architecture

```text
RSS / Hacker News
       |
       v
LangGraph: collect -> normalize -> filter -> analyze -> cluster -> persist
       |                                                   |
       +------------------ Qwen (optional) ----------------+
                                                           v
                                                       SQLite
                                                           |
                                                     FastAPI /docs
```

## 1. Requirements

- Python 3.11+
- Network access to configured public feeds and Hacker News Algolia API
- Optional: an OpenAI-compatible model endpoint serving Qwen

## 2. Install

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

### Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
cp .env.example .env
```

## 3. Configure local Qwen

Edit `.env`:

```dotenv
LLM_ENABLED=true
LLM_BASE_URL=http://YOUR_MODEL_SERVER:PORT/v1
LLM_API_KEY=local
LLM_MODEL=YOUR_DEPLOYED_QWEN_MODEL_ID
LLM_TIMEOUT=90
MAX_CONCURRENCY=4
LLM_CONCURRENCY=1
```

The endpoint must implement the OpenAI-compatible Chat Completions API. The model name must match the identifier exposed by your serving runtime. Your deployed model file name (Qwen-3.8-Flash-Next IQ3_S) may differ from the API model identifier; use the ID returned or accepted by your inference server. `LLM_CONCURRENCY=1` is a conservative starting point for local inference; increase it only after measuring GPU memory and latency. If your endpoint is on the same machine, use `127.0.0.1`; if the app runs in Docker, `127.0.0.1` refers to the container, not the host.

Set `LLM_ENABLED=false` to run without a model. The pipeline then uses a deterministic rule-based fallback so collection, clustering, persistence, and API paths can be smoke-tested without GPU inference.

## 4. Configure sources

Edit `configs/sources.yaml`. Each RSS source has an `id`, `name`, `url`, and optional `category`. Hacker News queries are configured separately. A failed source is recorded in the run's `errors` and does not stop other sources.

The included feed URLs are starter examples, not a guarantee that every upstream feed will remain available. Check each source's current feed URL and usage policy before production use.

## 5. Run once

```bash
airadar run
```

Or:

```bash
python -m app.cli run
```

The default database is `data/radar.db`.

## 6. Start the API

```bash
airadar serve --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Database and record counts |
| GET | `/api/v1/articles?limit=50` | Recent articles |
| GET | `/api/v1/events?limit=50` | Ranked events |
| GET | `/api/v1/runs?limit=20` | Recent execution history |
| POST | `/api/v1/runs` | Trigger one collection and analysis run |

## 7. Tests

```bash
pytest -q
```

## 8. Docker

```bash
cp .env.example .env
# Edit .env first, especially DATABASE_URL and LLM settings.
docker compose up --build -d
docker compose logs -f
```

The SQLite database is persisted in `./data`. If Qwen runs on the Docker host, set `LLM_BASE_URL=http://host.docker.internal:8001/v1` in `.env`; the Compose file maps `host.docker.internal` for Linux Docker as well. If the model server runs in another container on the same Compose network, use that service name and its internal port instead.

## Known limitations before production

1. Event clustering in v0.1 is title-token similarity, not embedding-based semantic clustering.
2. `publisher_domain` currently uses the article hostname; it does not yet resolve registrable domains (for example, `news.example.co.uk`) or publisher ownership groups. It is a first-pass independent-domain estimate, not a verified publisher identity.
3. Cross-run event continuity links a new cluster to a stored event only when they share article IDs. A story re-reported under a different URL and never fetched again will not merge with its historical event; title- or embedding-based historical matching is not implemented. The graph also does not yet have a persistent LangGraph checkpointer, human approval interrupts, or scheduled execution.
4. RSS feed URLs are checked before the request (scheme allow-list, DNS-resolved address must be public). Redirect targets are still not revalidated, so do not expose feed-URL submission to untrusted users until redirect revalidation lands.
5. The database schema is intentionally small; migrations and retention policies are not included yet.
6. The LLM fallback catches per-item errors and continues, but prompt-injection defenses and source-content trust boundaries need further hardening.
7. API authentication, authorization, and rate limiting are not included. Do not expose the API directly to the public internet.

## Optional settings

| Variable | Default | Purpose |
|---|---|---|
| `SSRF_GUARD` | `true` | Reject feed URLs that are non-http(s) or resolve to non-public addresses |
| `EVENT_LINK_DAYS` | `14` | How far back new clusters may link to stored events by article-ID overlap |
| `REANALYZE_KNOWN_ARTICLES` | `false` | When `false`, articles already in the database reuse their stored analysis instead of triggering new model calls |

## Next engineering milestones

- Add per-host rate limiting and redirect-target revalidation to the RSS transport.
- Add a registrable-domain resolver and publisher ownership mapping.
- Add embedding-based candidate retrieval followed by LLM event verification.
- Add LangGraph SQLite checkpointing and run resume semantics.
- Add source health metrics, evaluation datasets, and precision/recall reports.
- Add scheduled execution and a Vue dashboard after the pipeline quality is measurable.

## License

MIT. If you port code from other MIT-licensed projects, retain their original copyright and license notices. This starter currently provides a fresh implementation and does not vendor their source files.
