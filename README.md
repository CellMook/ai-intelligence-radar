# AI Intelligence Radar

A local-first technology intelligence pipeline built with **LangGraph**, SQLite, FastAPI, and an optional OpenAI-compatible local model endpoint (for example, Qwen served by vLLM, llama.cpp, or Ollama).

> Version 0.1 is an executable starter, not a production-ready crawler. Source adapters are intentionally small and should be extended with per-source rate limits, robots/terms checks, stronger URL safety, and source-specific tests before exposing the service to untrusted users.

## What works in this starter

- Five source classes with source-level failure isolation: RSS feeds, Hacker News Algolia, GitHub repository releases (REST API), Reddit subreddit listings (public JSON), and arXiv category feeds (official Atom API).
- URL canonicalization, tracking-parameter removal, and per-article rejection of malformed URLs.
- Rule-based relevance pre-filtering with word-boundary keyword matching.
- Optional Qwen analysis through an OpenAI-compatible API; previously analyzed articles reuse stored results instead of re-calling the model (`REANALYZE_KNOWN_ARTICLES=false` by default).
- Per-run LLM usage accounting: token totals, call/failure counts by purpose, and latency persisted with each run record.
- Title-based event clustering (version-aware: two titles that disagree about a release number are never merged), then an optional semantic pass: article embeddings (OpenAI-compatible `/v1/embeddings`, cached in SQLite) link clusters that the title pass keeps apart, in up to `SEMANTIC_LINK_MAX_ROUNDS` rounds. Near-identical pairs link blind; everything in the review band below is decided by the model in one batched call per round, and any model failure leaves events unlinked.
- Independent publisher-domain counting.
- Cross-run event continuity: clusters link to a stored event either by shared article IDs (within `EVENT_LINK_DAYS`) or, when a story re-appears under a new URL, by embedding similarity to the stored event vector.
- Basic SSRF guard for configured feed URLs (scheme allow-list plus public-address check before the request).
- A daily brief node that regenerates a Chinese Markdown brief per run (Qwen-written trend commentary when enabled, deterministic rules otherwise) and stores it in the database.
- Durable runs: every node writes a LangGraph checkpoint to SQLite (`data/checkpoints.db`), each run is a checkpoint thread, and `airadar resume <run_id>` continues an interrupted run from its next node instead of collecting and analysing again. Runs that never finished stay visible in the `runs` table.
- Source health: per-source success/failure counters, latency, article counts and last error in the `source_health` table, plus automatic backoff — a source that fails `SOURCE_BACKOFF_AFTER_FAILURES` times in a row is skipped for `SOURCE_BACKOFF_SECONDS` instead of burning a request timeout every run.
- SQLite persistence for articles, events, runs, and briefs.
- FastAPI endpoints for health, articles, events, briefs, and triggering a run.
- Built-in fixed-interval scheduler (`airadar schedule`) with graceful SIGINT/SIGTERM shutdown.
- Web dashboard served by the same FastAPI process at `/`: event timeline with evidence chains, daily brief history, per-run LLM usage, and operations (resume unfinished runs, retry sources in backoff, trigger a run). No build step and no CDN — Vue is vendored under `web/vendor/` (MIT).
- Pytest coverage for URL normalization, filtering, clustering, the URL guard, brief rendering/storage, offline end-to-end graph runs, checkpoint resume after a mid-run crash, source health backoff, and the evaluation harness (metric maths plus structural checks on the shipped dataset).
- A measured quality baseline for filtering and clustering: `eval/labels.yaml` (hand-written judgements) → `eval/dataset.yaml` (97 articles: 84 real + 13 constructed cross-source copies) → `eval/report.md`. On that set the filter runs at precision 0.866 / recall 1.000 and pairwise event clustering at precision 1.000 / recall 1.000 with 0 labelled false merges; the same report shows what each threshold costs.

## Architecture

```text
RSS / Hacker News
       |
       v
LangGraph: collect -> normalize -> filter -> analyze -> cluster -> persist -> brief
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

Edit `.env`. On this development host the default points at **Ollama's OpenAI-compatible endpoint** (Ollama serves whatever model you name; list models with `curl http://127.0.0.1:11434/api/tags`):

```dotenv
LLM_ENABLED=true
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b        # smoke option; swap to a larger instruct model when GPU capacity frees up
LLM_TIMEOUT=240
LLM_CONCURRENCY=1
LLM_MAX_TOKENS=700
```

The endpoint must implement the OpenAI-compatible Chat Completions API. Any OpenAI-compatible server works the same way (vLLM, llama.cpp server, a hosted gateway). If your Qwen3.8 IQ3_S runtime exposes an OpenAI-compatible `/v1/chat/completions` base URL, set `LLM_BASE_URL` to it and `LLM_MODEL` to the model id it accepts — no code changes are needed. Model file names often differ from API model identifiers; use the id the server returns or accepts.

`LLM_MAX_TOKENS` caps completion length per call — the main cost guard for CPU/CPU-constrained local inference. `LLM_CONCURRENCY=1` is a conservative starting point; increase it only after measuring GPU memory and latency.

Set `LLM_ENABLED=false` to run without a model. The pipeline then uses a deterministic rule-based fallback so collection, clustering, persistence, and API paths can be smoke-tested without GPU inference.

Articles already in the database normally reuse their stored analysis (`REANALYZE_KNOWN_ARTICLES=false`). After switching to a better model, do a one-off backfill with `REANALYZE_KNOWN_ARTICLES=true airadar run`; leave the default off afterwards so scheduled runs stay cheap.

### LLM usage accounting

Every model call is metered into `stats.llm` and persisted with the run record (`runs.stats`): call counts and failures overall and per purpose (`article_analysis`, `brief_commentary`), prompt/completion/total tokens when the endpoint reports usage, plus total and max wall-clock latency. The CLI prints a one-line summary (`LLM: N calls (F failed), T tokens, Xs total, max Ys`), and the brief node rewrites the run record with final metrics after its own call. Endpoints that omit usage data are still counted (`usage_reported` tracks coverage).

## 4. Configure sources

Edit `configs/sources.yaml`. Five source classes are configured in separate blocks, each independently enable-able:

| Block | Shape | Notes |
|---|---|---|
| `rss` | list of `id`, `name`, `url`, optional `category` | any Atom/RSS feed |
| `hackernews` | `enabled`, `queries`, `max_results_per_query` | Algolia search API, no key needed |
| `github` | `enabled`, `repos` (`owner/name`), `max_releases_per_repo` | release notes + tags; set `GITHUB_TOKEN` for a 5000/hour limit |
| `reddit` | `enabled`, `subreddits`, `sort` (hot/new/top), `limit` | public JSON API; Reddit blocks many datacenter IPs, which surfaces as a recorded isolation error |
| `arxiv` | `enabled`, `categories` (`cs.AI`, `cs.CL`, ...), `max_results` | official API over HTTPS with abstracts and authors |

A failed source is recorded in the run's `errors` and does not stop other sources, and an invalid entry (malformed repo name, bad arXiv category) is recorded as a `config` error instead of aborting collection.

### Source health and backoff

Every fetch outcome is recorded per source id (successes, failures, consecutive failures, last error, last/average latency, articles collected). After `SOURCE_BACKOFF_AFTER_FAILURES` consecutive failures the collect node skips that source until `SOURCE_BACKOFF_SECONDS` have passed, which keeps a feed that is blocked or dead on your network from costing a full timeout on every run:

```bash
airadar sources                     # counters + status (healthy / degraded / backoff / due)
airadar sources --reset reddit:LocalLLaMA   # clear one source's counters so it is retried next run
airadar sources --reset             # clear all counters
```

(`GET /api/v1/sources/health` and `POST /api/v1/sources/reset?source_id=...` expose the same thing; the id goes in a query parameter because source ids contain `:` and `/`.) Skipping does not change the counters — the streak neither grows nor resets while a source is parked.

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

### Resume an interrupted run

Each run is a LangGraph checkpoint thread (`data/checkpoints.db`), and every run is recorded in the `runs` table before the graph starts. If the process dies — model endpoint down, host reboot, `kill -9`, Ctrl-C inside the scheduler — the run stays marked unfinished:

```bash
airadar resume            # resume the newest unfinished run
airadar resume <run_id>   # resume a specific run
```

`airadar resume` prints which node the checkpoint resumes from, and nodes that already completed are not re-executed: collection (including slow, timeout-prone sources) and completed work are reused. A node that was mid-flight when the process died re-runs from its start — at-least-once at node granularity — which is cheap here because article analysis and embeddings are cached in the database.

Set `CHECKPOINT_ENABLED=false` to run without persistence (nothing is resumable, and the checkpoint file stays untouched).

## 6. Start the API

```bash
airadar serve --host 0.0.0.0 --port 8000
```

默认只绑 `127.0.0.1`（`API_HOST` 可改）。上面显式写 `0.0.0.0` 的写法会把无鉴权的 API 与看板开放到网络上，CLI 会在启动时打印警告；跨机器访问请优先用 SSH 隧道或反向代理。

打开 `http://127.0.0.1:8000/docs`。

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Database and record counts |
| GET | `/api/v1/articles?limit=50` | Recent articles |
| GET | `/api/v1/events?limit=50&sort=importance\|recent` | Ranked events, or newest first for the timeline |
| GET | `/api/v1/runs?limit=20` | Recent execution history |
| GET | `/api/v1/briefs?limit=20` | Daily brief index |
| GET | `/api/v1/briefs/latest` | Latest daily brief (markdown + payload) |
| GET | `/api/v1/briefs/{brief_date}` | One brief by date label |
| POST | `/api/v1/runs` | Trigger one collection and analysis run |
| GET | `/api/v1/runs/unfinished` | Runs that never recorded an end (resume candidates) |
| POST | `/api/v1/runs/{run_id}/resume` | Resume an interrupted run from its checkpoint |
| GET | `/api/v1/sources/health` | Per-source counters, latency and the backoff decision |
| POST | `/api/v1/sources/reset?source_id=` | Clear one source's counters (or all, when omitted) |

### Dashboard

`airadar serve` also serves a single-page dashboard at `http://127.0.0.1:8000/` (the API stays under `/api/v1`, docs at `/docs`):

| 标签页 | 内容 |
|---|---|
| 事件时间线 | 按 `last_seen` 分组的事件卡，含重要性条、独立域名数、分类筛选、关键词搜索，以及展开后的证据链（该事件下的文章链接与模型给出的判断理由） |
| 日报 | 按日期切换历史日报，渲染 brief 的 Markdown（转义优先的内置渲染器，不引入第三方 Markdown 库） |
| LLM 用量 | 各次运行的调用数、失败数、prompt/completion token、模型总耗时与最长单次耗时，点击一行看 `by_purpose` 构成 |
| 运维 | 未完成运行的「从断点恢复」、信源健康表（状态、连续失败、平均延迟、退避剩余时间、「立即重试」）、最近运行列表、「立即运行一次」 |

页面顶部会在有未完成运行或信源退避时给出提示条。所有数据来自上表接口，读写操作（恢复、重置、立即运行）都需要确认后才发出。

`web/` 是纯静态文件：`index.html` + `app.js` + `markdown.js` + `styles.css`，加 `web/vendor/vue.global.prod.js`（Vue 3.5.13，MIT，许可证同目录）。没有 Node/npm 构建步骤，也不需要外网；改动 `web/` 后刷新页面即可生效。

## 7. Daily brief and scheduling

Every pipeline run regenerates today's Chinese daily brief (`briefs` table, one row per date, upserted). The trend commentary is written by Qwen when `LLM_ENABLED=true`, and by deterministic rules otherwise; a failed model call falls back to rules and is recorded in the run's `errors`, never losing the brief itself.

Run the pipeline on a fixed interval with the built-in scheduler:

```bash
airadar schedule   # one run every SCHEDULE_INTERVAL_MINUTES; SIGINT/SIGTERM stop it cleanly
```

本机部署推荐 systemd timer（见第 9 节）；内置 `airadar schedule` 适合手动长跑或前台观察。**两者不要同时开**，否则会并发跑流水线。

## 8. Tests

```bash
pytest -q
```

87 个测试覆盖：URL 规范化与去重、关键词过滤（词边界）、SSRF 守卫、五种信源解析与配置错误隔离、嵌入语义链接与阈值判定（含多轮链接）、日报渲染与存储、每次运行的 LLM 用量统计、检查点断点续跑（含模拟崩溃后 collect 不重跑）、信源健康计数与退避、看板静态资源与相关接口（含转义优先的 Markdown 渲染器）、评测脚本的指标数学与评测集结构校验（装了 node 时看板检查直接执行）。

看板还有一份可选的浏览器级渲染检查（jsdom 挂载真实 Vue 组件，打到运行中的服务，只发 GET）：

```bash
airadar serve --port 8000 &      # 先起服务
npm i jsdom                      # 仅开发检查，不是项目依赖
node scripts/dashboard_render_check.mjs http://127.0.0.1:8000
```
它在真实数据上验证 17 项：事件卡与按天分组、排序/分类/搜索联动、证据链展开、日报渲染、LLM 用量表与 `by_purpose` 明细、信源状态。没装 jsdom 时会直接提示并退出码 2。

## 9. 部署（原生 systemd，本项目不打包镜像）

本项目只在宿主机上运行：Python venv + `airadar` CLI，数据是仓库目录下的 `data/*.db`，模型走你已经部署好的 `LLM_BASE_URL` / `EMBEDDING_BASE_URL`。**不提供也不维护 Docker 镜像**（模型服务本身在宿主机，容器只会多一层网络与卷的间接性，收益不成比例）。

`deploy/systemd/` 提供三个单元：`airadar.service`（API + 看板，绑 `127.0.0.1`）、`airadar-run.service`（一次流水线运行）、`airadar-run.timer`（每 6 小时一次）。

```bash
# 1) 装代码与依赖
sudo useradd --system --create-home --home-dir /opt/ai-intelligence-radar radar
sudo -u radar git clone <repo> /opt/ai-intelligence-radar      # 或 rsync 本仓库
cd /opt/ai-intelligence-radar
sudo -u radar python3.12 -m venv .venv
sudo -u radar .venv/bin/pip install -e .
sudo -u radar cp .env.example .env && sudo -u radar $EDITOR .env   # DATABASE_URL、LLM_BASE_URL 等

# 2) 装单元（单元里写死的路径就是 /opt/ai-intelligence-radar，换路径要一并改）
sudo cp deploy/systemd/airadar.service deploy/systemd/airadar-run.service deploy/systemd/airadar-run.timer /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/airadar*.service   # 语法与依赖检查
sudo systemctl daemon-reload
sudo systemctl enable --now airadar.service airadar-run.timer
systemctl list-timers 'airadar-*'
journalctl -u airadar.service -f
```

要点：

- **只开 timer，别再开 `airadar schedule`**，否则并发跑同一条流水线。
- 单元默认把 API 绑在 `127.0.0.1`；要从别的机器看看板，用 SSH 隧道（`ssh -L 8000:127.0.0.1:8000 <host>`）或反向代理，**不要**直接把 `--host` 改成 `0.0.0.0` —— API 目前没有鉴权，`POST /api/v1/runs` 谁都能触发本地推理。
- 单元带 `ProtectSystem=strict` + `ReadWritePaths=<repo>/data`，进程只能写数据目录。如果你的仓库路径不是 `/opt/ai-intelligence-radar`，`WorkingDirectory`、`EnvironmentFile`、`ExecStart`、`ReadWritePaths` 都要同步改。
- 崩溃后的恢复：`sudo -u radar /opt/ai-intelligence-radar/.venv/bin/airadar resume`（每次运行都是检查点线程，未完成运行会留在 `runs` 表里）。

## 10. 过滤与聚类质量评测（精确率 / 召回率）

评测跑的是流水线**同一批函数**（`rule_relevance`、`_title_clusters`、`_semantic_link`），所以阈值是测量出来的，不是猜的。

```bash
.venv/bin/python scripts/build_eval_dataset.py         # labels.yaml + 当前库 -> eval/dataset.yaml
.venv/bin/python scripts/evaluate.py --llm             # 阈值扫描 + 真实模型复核 -> eval/report.md
.venv/bin/python scripts/evaluate.py --no-embedding    # 只看过滤与标题通道（完全离线，不连模型）
```

三个文件分工明确：

| 文件 | 作用 |
|---|---|
| `eval/labels.yaml` | 唯一手写判定层：哪些不相关、同事件组、困难负例、构造副本。判定标准写在文件头 |
| `eval/dataset.yaml` | 生成物：按 id 从数据库**原样复制**正文/URL/信源，再加构造副本；自包含，评测时不连库 |
| `eval/report.md` | 测量输出（同名 `.json` 是原始数据，给回归对比用） |

数据集：97 篇 = 84 篇真实快照 + 13 篇**构造的跨源副本**（同一事件换成别的发布方视角／中文标题，域名一律 `*.example.*`）。构造是必需的：现网快照里跨源重复为 0（日报显示「多源印证 0 个」），不构造就测不出召回。规模：12 个同事件组 → 14 个必须合并的对；9 个困难负例（相邻版本、兄弟包）明确禁止合并。

### 关键词过滤（正类 = 人工判定应跟踪）

| `MIN_RELEVANCE_SCORE` | 保留 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|
| 0.20 **（生产）** | 97 | 0.866 | 1.000 | 0.928 |
| 0.30 | 74 | 0.878 | 0.774 | 0.823 |
| 0.50 | 58 | 0.966 | 0.667 | 0.789 |
| 0.90 | 18 | 0.944 | 0.202 | 0.333 |

结论：0.2 是 F1 峰值，收紧到 0.5 只换来 12 篇噪声减少却砍掉 28 篇相关文章 —— 过滤是**故意的召回优先闸门**，精度由后面的重要度排序与日报 Top-15 提供。留在闸门里的 13 篇噪声全是非 LLM 的 ML 论文（视觉、机器人、临床、HCI），加黑名单词是打地鼠，不做。

### 事件聚类（成对判定：同事件组的两篇必须同簇）

标题通道（阈值扫描，误合并对数）：0.60→0、0.78（生产）→0、0.95→0。修复前同一批数据在 0.78 下有 **16 对误合并**，其中 6 对正是困难负例（`langgraph-sdk==0.4.13` vs `0.4.12` 标题相似度 0.95）。

语义通道（`SEMANTIC_REVIEW_THRESHOLD=0.65`，含真实模型复核）：

| `SEMANTIC_AUTO_THRESHOLD` | 自动链接 | 询问模型 | 模型判定链接 | 簇数 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|---|---|---|
| 0.80 | 17 | 14 | 0 | 77 | 0.519 | 1.000 | 0.683 |
| 0.90 | 12 | 19 | 2 | 80 | 0.737 | 1.000 | 0.848 |
| 0.95 | 4 | 28 | 7 | 83 | 0.933 | 1.000 | 0.966 |
| 0.98 **（生产）** | 0 | 33 | 10 | 84 | **1.000** | **1.000** | **1.000** |

读法：生产配置下 **14 个正确链接全部由模型复核判定，盲链接 0 个**；把自动阈值降到 0.80，召回照样 1.000，精确率却掉到 0.519（13 对误合并）——因为相邻版本的嵌入余弦就在 0.85–0.95 这一段。这就是 0.98 这个"高到几乎不自动链接"的值成立的原因。

### 这轮评测暴露并修掉的三个真实问题

| 问题（测得） | 修法 | 前 → 后 |
|---|---|---|
| 标题通道把相邻版本／兄弟包并成一个事件（16 对误合并，6 对是明确禁止的） | `_title_clusters` 比较标题里的版本号：两边都有版本号且不同 → 不合并（`VERSION_RE`） | 精确率 0.158 → 1.000，误合并 16 → 0 |
| 三源事件接不全：贪心匹配每轮每侧只留一个伙伴，第三个来源连问题都没被问 | 语义链接改为最多 `SEMANTIC_LINK_MAX_ROUNDS=2` 轮，每轮合并后重算质心，无链接即停 | 召回 0.857 → 1.000（真实运行：现网快照没有跨源重复，11 个复核对里 9 个判否、2 个是跨运行接续判是，符合预期） |
| `vLLM` 里的 `llm` 被词边界规则挡掉，3 篇 vLLM 报道过滤得分 0；关键词表没有中文术语 | `configs/sources.yaml` 补 `vllm`/`sglang`/`ollama`/`llama.cpp`/`multimodal`/`fine-tuning` 与中文术语 | 过滤召回 0.964 → 1.000，精确率不变 |

### 这套数字的边界（务必先看）

- 标签是我（agent）逐个判的，`labels.yaml` 里已标 `待人工复核`；换人复核后数字可能变。
- 97 篇 / 14 个正对：这是**可回归的基线**，不是统计显著的质量保证；换语料或加信源后要重跑 `build_eval_dataset.py` + `evaluate.py`。
- 构造副本的召回收益只在构造副本上可测（当前真实信源全是英文，中文关键词的真实收益无法验证）。
- 评测覆盖的是"同一批文章内的合并"；跨运行的事件接续（`events` 表 + 事件向量）另有测试，但未在这份 P/R 里。
- `--llm` 那一列不是逐位可复现的：复核判定来自本地模型，同一对材料两次跑可能给不同答案（去掉 `--llm` 后，过滤表与自动链接部分是可复现的）。回归对比看 `eval/report.md.json` 的 TP/FP/FN 计数，别盯单个判定。

## Known limitations before production

1. Event clustering is two-stage: title-token similarity first, then embedding similarity plus model verification. The title pass is **version-aware**: two titles that both carry a release number and disagree about it are never merged, which removed all 16 measured false-merge pairs (6 of them labelled hard negatives, for example `langgraph-sdk==0.4.13` vs `0.4.12` at similarity 0.95). The rule is deliberately conservative — an article whose title names two different release numbers ("Claude 3.5 vs 3.7 compared") will not merge with either single-release story. Within-run semantic linking repeats at most `SEMANTIC_LINK_MAX_ROUNDS` rounds because greedy matching gives each cluster only one partner per round; a four-source story may still need more rounds. Event vectors are stored as JSON and compared in Python, which is comfortable up to a few thousand events; beyond that move to a real vector index.
2. `publisher_domain` currently uses the article hostname; it does not yet resolve registrable domains (for example, `news.example.co.uk`) or publisher ownership groups. It is a first-pass independent-domain estimate, not a verified publisher identity.
3. Cross-run event continuity links a new cluster to a stored event by article-ID overlap or, when a story re-appears under a new URL, by embedding similarity to the stored event vector. Runs are checkpointed per node, so a resume is **at-least-once at node granularity**: the node that was executing when the process died re-runs from its start (the analysis and vector caches make that re-run cheap). Human approval interrupts are not implemented yet.
4. RSS feed URLs are checked before the request (scheme allow-list, DNS-resolved address must be public). Redirect targets are still not revalidated, so do not expose feed-URL submission to untrusted users until redirect revalidation lands.
5. The database schema is intentionally small; migrations and retention policies are not included yet.
6. The LLM fallback catches per-item errors and continues, but prompt-injection defenses and source-content trust boundaries need further hardening.
7. API authentication, authorization, and rate limiting are not included. Do not expose the API directly to the public internet.
8. GitHub collection is unauthenticated by default (60 requests/hour per IP) and Reddit rejects many datacenter IP ranges, so those two classes may record isolation errors until `GITHUB_TOKEN` is set or the network changes. Collection stays correct in the meantime — the other sources still complete the run. Source health now makes this visible and stops the repeated timeouts from costing time (`airadar sources`).
9. The dashboard inherits limitation 7: it has no login, and its buttons call the mutating endpoints (trigger a run, resume a run, reset a source). Bind it to localhost or a private network. It also loads at most 200 events and 300 articles per refresh and does not poll — press 刷新 to reload.
10. The keyword filter is a measured recall-first gate: precision 0.866 / recall 1.000 at `MIN_RELEVANCE_SCORE=0.2`, and the residual noise is non-LLM ML papers from arXiv. Tightening the threshold is measurably worse overall (F1 0.928 → 0.789 at 0.5), so precision is expected to come from importance ranking and the brief's Top-15 cut rather than from the filter. The evaluation labels behind those numbers were written by an agent and are marked `待人工复核` in `eval/labels.yaml`.

## Optional settings

| Variable | Default | Purpose |
|---|---|---|
| `DASHBOARD_DIR` | `web` | Static dashboard directory served at `/`; set to a missing directory to disable the dashboard |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | Default bind for `airadar serve` (loopback: the API has no authentication) |
| `SSRF_GUARD` | `true` | Reject feed URLs that are non-http(s) or resolve to non-public addresses |
| `EVENT_LINK_DAYS` | `14` | How far back new clusters may link to stored events by article-ID overlap |
| `REANALYZE_KNOWN_ARTICLES` | `false` | When `false`, articles already in the database reuse their stored analysis instead of triggering new model calls |
| `BRIEF_WINDOW_HOURS` | `24` | Events considered by the daily brief |
| `BRIEF_MAX_EVENTS` | `15` | Maximum events listed in the daily brief |
| `BRIEF_TIMEZONE` | `UTC` | Timezone used for the brief's date label (for example `Asia/Shanghai`) |
| `SCHEDULE_INTERVAL_MINUTES` | `360` | Interval between runs in `airadar schedule` (minimum 15) |
| `SOURCE_BACKOFF_AFTER_FAILURES` | `3` | Consecutive failures before a source is skipped; `0` disables backoff |
| `SOURCE_BACKOFF_SECONDS` | `3600` | How long a failing source stays skipped before it is retried |
| `LLM_MAX_TOKENS` | `1024` | Completion cap per model call; the main cost guard for local inference |
| `CHECKPOINT_ENABLED` | `true` | Persist LangGraph checkpoints so runs are resumable |
| `CHECKPOINT_PATH` | `data/checkpoints.db` | SQLite file for checkpoints (separate from the main database) |
| `GITHUB_TOKEN` | empty | Optional GitHub token; raises the API rate limit from 60 to 5000 requests/hour |
| `EMBEDDING_ENABLED` | `false` | Enable the semantic linking pass (requires `EMBEDDING_MODEL`) |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` | Ollama / empty | Independent OpenAI-compatible embedding endpoint |
| `SEMANTIC_AUTO_THRESHOLD` | `0.98` | At or above this cosine similarity clusters link without asking the model; measured duplicates sit ≥0.99 while *adjacent releases* sit 0.85-0.95, so the auto band is intentionally almost never blind |
| `SEMANTIC_REVIEW_THRESHOLD` | `0.65` | Below the auto threshold and above this one, the model decides whether two clusters are the same event |
| `SEMANTIC_MAX_REVIEW_PAIRS` | `30` | Cap on verification questions per round (each side keeps only its best partner per round) |
| `SEMANTIC_LINK_MAX_ROUNDS` | `2` | Linking rounds per run; needed because greedy matching gives each cluster one partner per round (measured: round 2 recovered the third source of a three-source event) |
| `TITLE_CLUSTER_THRESHOLD` | `0.78` | Title-token/sequence similarity needed to merge in the title pass; release numbers are compared separately and block merges when they disagree |

Calibrate the two thresholds on your own corpus rather than copying defaults:

```bash
python -m scripts.calibrate_similarity --limit 80
```

It embeds stored articles and prints the similarity distribution plus the highest-similarity pairs, split by same-domain and cross-domain. On this project's data, true duplicates scored ≥0.99 while *adjacent versions of the same project* scored 0.85-0.95 — which is why the band below the auto threshold is decided by the model instead of a higher cut-off.

## Next engineering milestones

- Add per-host rate limiting and redirect-target revalidation to the RSS transport.
- Add a registrable-domain resolver and publisher ownership mapping.
- Move event vectors into a proper vector index (or sqlite-vec) once the corpus outgrows in-process cosine comparison.
- Extend the evaluation set beyond 97 articles and have a human confirm the labels in `eval/labels.yaml`; add cross-run continuity (stored events + event vectors) to the same pairwise measurement, which the current report does not cover.
- Show the evaluation report and its threshold sweeps as a dashboard tab, so a threshold change is reviewed in the same place the pipeline is watched.
- Add human approval interrupts (`interrupt_after`) on the expensive or irreversible nodes, now that checkpoints make a paused run resumable.
- Add a read-only role or a simple token to the dashboard's mutating endpoints (trigger run, resume, source reset), since the API has no auth.
- Poll or push dashboard updates (SSE) and paginate the timeline beyond the current 200-event window.

## License

MIT. If you port code from other MIT-licensed projects, retain their original copyright and license notices.

Vendored third-party file (needed because the dashboard must work offline):

| File | Project | License |
|---|---|---|
| `web/vendor/vue.global.prod.js` | Vue 3.5.13 (runtime + template compiler, production build) | MIT — full text in `web/vendor/LICENSE-vue.txt` |
