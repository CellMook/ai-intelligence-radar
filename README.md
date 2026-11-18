# AI Intelligence Radar

A local-first technology intelligence pipeline built with **LangGraph**, SQLite, FastAPI, and an optional OpenAI-compatible local model endpoint (for example, Qwen served by vLLM, llama.cpp, or Ollama).

> Version 0.1 is an executable starter, not a production-ready crawler. Source adapters are intentionally small and should be extended with robots/terms checks, per-source rate limits beyond the RSS transport, stronger URL safety, and source-specific tests before exposing the service to untrusted users.

## What works in this starter

- Five source classes with source-level failure isolation: RSS feeds, Hacker News Algolia, GitHub repository releases (REST API), Reddit subreddit listings (public JSON), and arXiv category feeds (official Atom API).
- URL canonicalization, tracking-parameter removal, and per-article rejection of malformed URLs.
- Rule-based relevance pre-filtering with word-boundary keyword matching.
- Optional Qwen analysis through an OpenAI-compatible API; previously analyzed articles reuse stored results instead of re-calling the model (`REANALYZE_KNOWN_ARTICLES=false` by default).
- Per-run LLM usage accounting: token totals, call/failure counts by purpose, and latency persisted with each run record.
- Title-based event clustering (version-aware: two titles that disagree about a release number are never merged), then an optional semantic pass: article embeddings (OpenAI-compatible `/v1/embeddings`, cached in SQLite) link clusters that the title pass keeps apart, in up to `SEMANTIC_LINK_MAX_ROUNDS` rounds. Near-identical pairs link blind; everything in the review band below is decided by the model in one batched call per round, and any model failure leaves events unlinked.
- Independent-publisher counting in two layers: a vendored Public Suffix List collapses subdomains (`news.example.co.uk` and `blog.example.co.uk` count once as `example.co.uk`, while `foo.github.io` and `bar.github.io` stay separate because private-section rules are included), then an optional `configs/publishers.yaml` ownership map groups domains controlled by the same organization (`google.com` + `blog.google` → one publisher). Both layers are offline, deterministic, and add no runtime dependency; `source_domains` keeps the raw domain evidence behind every count. The same file's `evidence:` section carries the tier lists plus `farm` / `mirror` / `relay_markers`, and the event's `verified_source_count` counts only trusted, non-syndicated chains (mirrors mapped back, byte-identical reprints merged).
- Cross-run event continuity: clusters link to a stored event either by shared article IDs or, when a story re-appears under a new URL, by embedding similarity to the stored event vector; both paths only consider events last seen within `EVENT_LINK_DAYS`. Stored vectors are mirrored into a sqlite-vec KNN index (one vec0 table per embedding model and dimension) when the extension loads; the JSON table stays the source of truth and the fallback scan, so a missing extension changes speed, not behaviour.
- SSRF guard for feed fetches: configured URLs are checked before the request, RSS redirects are followed manually so every hop is revalidated (scheme allow-list plus public-address check) and capped, and requests to one host are spaced by a limiter shared across all RSS feeds.
- A daily brief node that regenerates a Chinese Markdown brief per run (Qwen-written trend commentary when enabled, deterministic rules otherwise) and stores it in the database.
- Durable runs: every node writes a LangGraph checkpoint to SQLite (`data/checkpoints.db`), each run is a checkpoint thread, and `airadar resume <run_id>` continues an interrupted run from its next node instead of collecting and analysing again. Runs that never finished stay visible in the `runs` table. An optional human approval gate (`REQUIRE_APPROVAL`) pauses a run before the analysis node via LangGraph `interrupt()` and resumes it with `Command(resume=...)`; rejection ends the run without persisting articles, events, or a brief.
- Source health: per-source success/failure counters, latency, article counts and last error in the `source_health` table, plus automatic backoff — a source that fails `SOURCE_BACKOFF_AFTER_FAILURES` times in a row is skipped for `SOURCE_BACKOFF_SECONDS` instead of burning a request timeout every run.
- SQLite persistence for articles, events, runs, and briefs.
- FastAPI endpoints for health, articles, events, briefs, the evaluation report, and triggering a run.
- API access control sized for a local-first deployment: a shared operator bearer token (`API_TOKEN`) plus optional named per-user tokens (`configs/users.yaml`: `viewer` = read-only, `admin` = operator with a name in the audit), enforced by middleware over `/api/*` (health stays public), with a same-site guard that refuses cross-site writes even when no token is set.
- Built-in fixed-interval scheduler (`airadar schedule`) with graceful SIGINT/SIGTERM shutdown.
- Web dashboard served by the same FastAPI process at `/`: event timeline with evidence chains (paged past 200 events with a 加载更多 button), daily brief history, per-run LLM usage, evaluation report with threshold sweeps, and operations (approve/reject a paused run, resume unfinished runs, retry sources in backoff, trigger a run). An SSE stream (`/api/v1/stream`) re-checks a database fingerprint every few seconds and the dashboard auto-refreshes when it moves, so runs started by systemd timers show up without manual reload. No build step and no CDN — Vue is vendored under `web/vendor/` (MIT).
- Pytest coverage for URL normalization, registrable-domain resolution (PSL exact/wildcard/exception rules, IDN forms, private suffixes), publisher ownership grouping (config validation, subdomain/URL normalization, owner-based event counts), provenance tiering (tier assignment order, farm-link downgrade, mirror mapping, event-level corroboration chains, the one-off backfill), filtering, clustering, the URL guard and RSS redirect/rate-limit transport, sqlite-vec event-vector indexing (KNN, recency window, lazy backfill, deletion cleanup, JSON fallback), brief rendering/storage (trusted events vs. unverified leads), offline end-to-end graph runs, checkpoint resume after a mid-run crash, source health backoff, and the evaluation harness (metric maths, structural checks on the shipped dataset, tier labels re-checked against the shipped policy, and the committed report accounting for every false positive).
- Deterministic provenance tiering (`app/evidence.py`, no model call): every article gets an `evidence_tier` (`primary` / `authoritative` / `social` / `aggregator` / `unknown`) from the domain lists in `configs/publishers.yaml`, social-adapter identity, and outbound links in the body (a toot whose only substance is a link to a model-info farm is classified as the farm). The hot list and the brief only accept `primary`/`authoritative`; everything else is filed as an unverified lead. `verified_source_count` counts trusted, non-syndicated evidence chains only (owner-deduplicated, mirrors mapped back, byte-identical cross-domain reprints merged), and it is what the importance boost uses.
- A measured quality baseline for filtering, clustering, and tiering: `eval/labels.yaml` (hand-written judgements, frozen article ids) → `eval/dataset.yaml` (127 articles: 114 real + 13 constructed cross-source copies; 14 of them carry an evidence-tier label) → `eval/report.md`. On that set the filter runs at precision 0.898 / recall 1.000, within-run pairwise event clustering at precision 0.938 / recall 0.833 with 0 labelled hard negatives merged, cross-run continuity (stored events → a fresh run) at 1.000 / 0.938 over 16 labelled pairs, and the tier rules agree with the human labels on 14/14; the same report shows what each threshold costs, and itemises every false positive.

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
| `rss` | list of `id`, `name`, `url`, optional `category`, optional `fallback_urls`, optional `max_items` | any Atom/RSS feed; `max_items` keeps only the newest N entries (aggregator feeds ship years of history) |
| `hackernews` | `enabled`, `queries`, `max_results_per_query` | Algolia search API, no key needed |
| `github` | `enabled`, `repos` (`owner/name`), `max_releases_per_repo` | release notes + tags; set `GITHUB_TOKEN` for a 5000/hour limit |
| `reddit` | `enabled`, `subreddits`, `sort` (hot/new/top), `limit` | public JSON API; Reddit blocks many datacenter IPs, which surfaces as a recorded isolation error |
| `bsky` | `enabled`, `accounts` (handles), `posts_per_account`, `filter`, `min_likes` | Bluesky public AppView: no key or account, and posts carry like/repost/reply counts (the hotness signal); see the free-X section below |
| `arxiv` | `enabled`, `categories` (`cs.AI`, `cs.CL`, ...), `max_results` | official API over HTTPS with abstracts and authors |

A failed source is recorded in the run's `errors` and does not stop other sources, and an invalid entry (malformed repo name, bad arXiv category) is recorded as a `config` error instead of aborting collection.

RSS is the hardened adapter: redirects are followed manually (httpx's automatic redirects would fetch the target before it can be checked), every hop goes through the SSRF guard, the chain is capped at `RSS_MAX_REDIRECTS`, and requests to one host are spaced by `RSS_HOST_MIN_INTERVAL` seconds. The limiter is shared across all RSS feeds in the process, so two feeds on the same host cannot fire simultaneously.

### Feed fallback URLs

An RSS entry can list alternative addresses that are tried, in order, when the primary URL fails (HTTP error, connection failure, or a redirect the guard rejects):

```yaml
rss:
  - id: openai-blog
    name: OpenAI Blog
    url: https://openai.com/blog/rss.xml
    fallback_urls:
      - https://openai.feedpress.app/feed   # mirror, used only if the primary fails
```

The primary URL is always tried first, so a healthy feed never touches the mirrors. A fallback that passes the SSRF guard is fetched normally; a private or non-HTTP fallback is rejected per candidate before any request, same as a redirect. Only when every URL fails is the source recorded as an error (the message lists each attempted URL and why it failed). Article identity stays keyed to the configured `url` — collecting through a mirror does not create duplicate events. A `fallback_urls` value that is not a list is recorded as a `config` error and the source runs without fallbacks.

### Redirect self-healing

When a configured feed URL answers *successfully but via a redirect*, the final address is stored in a `feed_overrides` table and tried first on later runs, so a feed that moved permanently stops paying its redirect chain on every request. The rules are deliberately narrow:

- Only a success that **started at the configured URL** teaches anything — a fetch served by a fallback URL changes nothing, and a failed run writes nothing.
- The override applies only while the config still lists the URL that was current when the redirect was observed; edit the feed URL and the learned state is inert.
- If the configured URL answers directly again, the override is forgotten automatically.
- `airadar sources --reset` (and `POST /api/v1/sources/reset`) clears learned redirects together with the health counters, so an operator can always force a fresh start.

The CLI and the dashboard show which source is currently fetched from a learned address (`redirect_override` in `GET /api/v1/sources/health`).

### Source health and backoff

Every fetch outcome is recorded per source id (successes, failures, consecutive failures, last error, last/average latency, articles collected). After `SOURCE_BACKOFF_AFTER_FAILURES` consecutive failures the collect node skips that source until `SOURCE_BACKOFF_SECONDS` have passed, which keeps a feed that is blocked or dead on your network from costing a full timeout on every run:

```bash
airadar sources                     # counters + status (healthy / degraded / backoff / due)
airadar sources --reset reddit:LocalLLaMA   # clear one source's counters so it is retried next run
airadar sources --reset             # clear all counters
```

(`GET /api/v1/sources/health` and `POST /api/v1/sources/reset?source_id=...` expose the same thing; the id goes in a query parameter because source ids contain `:` and `/`.) Skipping does not change the counters — the streak neither grows nor resets while a source is parked.

The included feed URLs are starter examples, not a guarantee that every upstream feed will remain available. Check each source's current feed URL and usage policy before production use.

### 发布方归属映射

`configs/publishers.yaml` 把同一组织控制的多个可注册域名归到一个 owner 下。事件里的 `source_count` 是**归属分组后的独立发布方数**，`source_owners` 是分组标签，`source_domains` 保留原始域名证据；未配置的域名各自算一个发布方。

```yaml
owners:
  Google:
    - google.com
    - blog.google
    - deepmind.com
  OpenAI:
    - openai.com
```

- 只匹配可注册域名（eTLD+1），子域自动折叠，不需要逐条写 `news.google.com`；带 scheme 的 URL 也会归一化。
- 同一域名写进两个 owner 会在加载时报错，而不是悄悄选一个。
- 平台域名（`github.com`、`arxiv.org`、`reddit.com`）默认不并入其母公司：平台承载的是独立发布者；公司自有的独立博客域名（如 `github.blog`）可以归组。
- 文件缺失等于“没有配置归属”，每个域名各自计数；文件格式错误会让本轮运行失败，避免产生看似合理但错误的独立信源数。
- 这是**人工维护的事实表**，不是实体识别：未收录的域名、跨域转载仍会各算一个发布方。改动后无需重启，下一次事件装配会按文件 mtime 重新加载。
- 历史事件不会自动回填 `source_count`/`source_owners`；新运行或与新事件合并时按当前映射重算。需要统一历史数据时，重新跑一次覆盖窗口的运行或自行迁移。

### 出处可信度分级（evidence tier）

流水线原本按「模型打分 + 独立域名数」排序：一条内容农场的页面、一条转述它的 Mastodon 帖子、一条官方发布，看起来是一样的——模型评的是**说法**，印证数数的是**域名**，而域名恰好是农场和镜像最会批量生产的东西。所以缺的不是信源数量，而是**出处可信度**这个维度（`app/evidence.py`，确定性判定，不调模型）。

| 分级 | 含义 | 能不能当证据 |
| --- | --- | --- |
| `primary` 官方一手 | 厂商/实验室/政府/论文/官方仓库的原始发布 | 能 |
| `authoritative` 权威媒体 | 有编辑责任的通讯社、报纸、专业科技媒体 | 能 |
| `social` 社交转述 | 微博客、论坛、视频、个人博客 | 只作线索 |
| `aggregator` 聚合/农场 | 日报摘要、模型信息站、SEO 内容站 | 只作线索 |
| `unknown` 未收录域名 | 刻意不信任 | 只作线索 |

判定顺序（可复现，写在代码与测试里）：

1. `configs/publishers.yaml` 的 `evidence:` 域名名单（按可注册域匹配，子域自动折叠）。
2. 社交适配器与状态 URL 识别：`bsky:` / `reddit:` 信源、`Mastodon` 信源名、`/@user/12345` 状态 URL——不需要枚举所有 Mastodon 实例。
3. 正文外链：社交帖若其实只是「某农场说……」，按外链降为 `aggregator`（`farm_link`）。
4. 转述标记（`来源称`、`据报道`、`reportedly`…）：只加 `relayed_claim` 标记，**永不**把已收录的官方/权威域名升降级。

名单里还有三个特殊键：`farm`（内容农场/模型信息站，本身按 `aggregator` 计）、`mirror`（镜像域映射回原站，转载不算第二个发布方）、`relay_markers`。

由此产生的三条硬规则：

- **热点榜与日报只收 `primary`/`authoritative`**；其余进「未证实线索」区（看板折叠区 + 日报文末），不计入热点、印证与发布方统计。
- **`verified_source_count`（可信发布方）只数可信、非转载的证据链**：按 owner 去重、镜像映射回原域、正文完全相同的跨域转载合并成 1 条链；社交与农场永远抬不高它。事件的 `importance_score` 也只按这个数加成，`source_count` 仍是含转述的透明总数（看板上两个 chip 并排显示）。
- 分级标准本身可回归测量：`eval/labels.yaml` 的 `evidence_tiers` 标注代表性文章，`scripts/evaluate.py` 报告第 5 节给出准确率与逐档混淆矩阵（当前 14/14，标注仍待人工复核）。

```bash
.venv/bin/airadar backfill-evidence --dry-run   # 看分布，不写库
.venv/bin/airadar backfill-evidence             # 给存量文章/事件重算 tier、可信发布方与评分
```

改名单不用重启进程（按文件 mtime 重载），但**已存库的文章不会自动改判**：新运行会按当前名单重算，历史数据用 `backfill-evidence` 一次性回填（评分列也同步重算，否则旧的转述加成会一直留在排序里）。

> 分级回答的是「这条信息从哪来」，不是「它是真是假」。`unknown` 是保守默认：新信源不会因为没被拉黑就自动进入可信层。

### 退役信源遗留的数据（airadar retire）

从 `configs/sources.yaml` 删掉一个信源只是**不再抓它**：它采过的文章、以及由这些文章组成的事件都还留在库里，热点榜、日报、评测继续把它们算进去。本项目实测：删掉 AINews 日报后库里仍留着它的 688 篇文章，而它是当时 `aggregator` 档的最大来源——「出处分布」读起来像库的性质，其实读的是一个已经不存在的信源的存量。

```bash
.venv/bin/airadar retire                                  # 只读审计：配置里没有、库里却有的 source id
.venv/bin/airadar retire --source ainews_smol --dry-run    # 看会删掉什么，不写库
.venv/bin/airadar retire --source ainews_smol              # 真删
```

- **判据不是手抄名单**：「在用」的定义来自 `build_sources()` 实例化出的适配器 `source_id`（流水线本身用的同一个函数），所以适配器改了 id 格式也不会把在用信源误判成退役——判错在这里等于删数据。
- **删文章不留下幽灵事件**：成员被清空的事件整条删除（连带 `event_vectors` 与 sqlite-vec 索引行）；仍有成员的事件按**剩余成员**重算域名、发布方、`source_count`/`verified_source_count`、tier、印证与评分，标题保持原样（已渲染的中文标题不会回退成英文原标题）。否则一条故事会在库里长期挂着「多源印证」，而第二个发布方已经不在了。
- **信源痕迹一并清掉**：该 id 的 `feed_overrides`（重定向自愈）与 `source_health` 计数都删除，看板的信源健康页不再列它。
- 仍在 `configs/sources.yaml` 里的 id 默认拒绝（删掉的只是历史文章，下次运行会重新收回来），要这么用得加 `--force`。

破坏性操作，先备份 `data/radar.db`。两个坑与回填相同：`resume` 一个退役前启动的运行会把退役文章**写回**（检查点存的是当时的 payload），回填分级也要在没有旧代码运行时进行。本项目实测删除：750 篇文章、468 个事件（成员全空）、重建 1 个混合事件（它剩下的成员是 CalMatters，payload 里连 tier 都没有，重算后变 `authoritative`）。

### 境外信源与代理（FETCH_PROXY）


部分信源（Reddit、某些 RSS/CDN）从某些网络环境直连不稳定。项目的做法是**只留标准代理接口，不内置任何代理/翻墙组件**：抓取层（RSS/GitHub/Reddit/arXiv/HN）全部走 `app/sources/client.py` 的统一工厂，设一个 `FETCH_PROXY` 就整体生效，代理客户端随便选（Xray/v2ray、Clash 等都会在本机开 HTTP/SOCKS5 混合端口，社区一键包同理）。

```bash
# .env：指向本机代理客户端的端口（端口以所用客户端为准）
FETCH_PROXY=http://127.0.0.1:7890     # HTTP（Clash 类混合端口）
FETCH_PROXY=socks5://127.0.0.1:1080   # SOCKS5
```

边界与语义：

- **只管信源**。`LLM_BASE_URL` / `EMBEDDING_BASE_URL`（通常是本机 Ollama/vLLM）从不走代理——把 localhost 绕出境只会坏掉模型调用；这条不变量有静态测试守着。
- **分流规则归代理客户端**。哪些域名直连、哪些走代理，由代理客户端自己的规则模式决定；radar 只负责把信源流量交给本地端口。不建议在 radar 里再做一套 per-source 代理开关，两层的开关叠起来排查更困难。
- **SSRF 守卫仍然生效，但代理下语义不同**：字面私有 IP（含每一跳重定向后的字面 IP）照旧拒绝；启用 `FETCH_PROXY` 后**域名不再本地解析**——连接在代理出口解析拨号，本地解析既无意义还可能被 DNS 污染误杀（实测：某网络对 `reddit.com` 返回伪造 IPv6 `2001::1`，直连模式据此拦截是正确的，代理模式再据此拦截就是 bug）。因此信源列表（`configs/sources.yaml`）保持只放可信信源；守卫防的是恶意 feed 把流水线引向内网，域名侧的分流最终由代理客户端规则把关。
- **健康/退避照常工作**：代理不通时的失败同样进入 `SOURCE_BACKOFF_*` 计数，代理恢复后用 `airadar sources --reset <id>` 立即重试。
- **实测过的两条替代路**（2026-11，境外出口 IP）：Reddit 的 JSON API（内置 `reddit:` 信源）对这类出口普遍 403（任何 UA 都一样），但 RSS 端点 `https://www.reddit.com/r/<sub>/hot.rss` 通常 200——把社区改写成 `rss:` 条目即可（本仓库默认配置已因此关闭 `reddit:` 并用 RSS 跟踪）；Google Research 的 blogspot 旧 feed 重定向到 Feedburner，部分出口不可达，直接用官方 feed `https://research.google/blog/rss/` 更稳（旧地址保留为 fallback）。
- **是否访问境外网络、用什么工具，请按你所在地的法律法规自行判断与选择**。本项目的代码与仓库不包含任何代理工具、节点或配置。

### X/Twitter 热点：免费渠道怎么选（2026-11 逐个实测）

「把 X 的热点抓回来」没有免费的正解：**官方 API 的免费档只能写、不能读**（读取要付费档），而过去用来读个人时间线的镜像站已经全灭。下表是在本部署（经代理出口）实测过的结果，配置照这张表选就行：

| 渠道 | 实测结果 | 结论 |
| --- | --- | --- |
| X 官方 API 免费档 | 没有读取接口（只能发帖） | 排除（付费方案按前提不考虑） |
| Nitter 系镜像（`xcancel.com`、`nitter.poast.org`、`nitter.space`、`lightbrd.com`、`nitter.privacyredirect.com`、`nitter.tiekoetter.com`） | 451 / 403 / 反机器人验证页 | 已死，别写进配置 |
| RSSHub 公共实例（`/twitter/user/…`） | Cloudflare 验证页 / 404 | 公共实例不可用；自建要塞 X cookie |
| X syndication 端点（`syndication.twitter.com/srv/timeline-profile/…`） | 可达但 `429` | 非官方、按 IP 限流、ToS 风险自担——本项目不实现 |
| 热搜聚合站（`getdaytrends.com`、`trends24.in`） | 一个 403，一个只给 HTML 没有 RSS | 需要扒 HTML，脆且踩灰区——不实现 |
| 聚合日报 RSS（The Rundown AI、TLDR AI、Ben's Bites） | 200，日更 | **在用**：它们已经把 X 热议读成公开 RSS |
| AINews（`news.smol.ai/rss.xml`） | 200，但最后一期停在 2026-09-09 | 已停更，摘掉（记录在此，别再挂回来） |
| Mastodon 标签 RSS（`https://hachyderm.io/tags/AI.rss`、`/tags/LLM.rss`） | 200，条目**没有** `<title>`（解析器已支持从正文派生标题） | **已摘掉**：标签时间线是公开社交转述流，只有「有人提过」没有「有人证实」，出处分级下永远落在「未证实线索」里，只会稀释信号。社交内容现在只通过 Bluesky 进来看板（`bsky:` 信源） |
| Bluesky 公开 AppView（`public.api.bsky.app`） | 200，无需 token/账号 | **在用**（`bsky:` 信源）。注意搜索接口被 WAF 挡、trending 接口 501。信源 id 取**配置里的时间线账号**而不是发帖人 handle：实测 getAuthorFeed 会带回别人发的帖子（`bsky:fry69.dev`、`bsky:timkellogg.me` 曾这样凭空出现），按发帖人派生 id 会造出配置里没有的 source id，健康计数会被拆开、`airadar retire` 也会把它们当成退役信源 |

于是这里的免费「X 热点」= **聚合日报（别人已经在读 X）+ 同批作者在开放网络上的账号（带互动计数）**。三点设计说明：

- **热度是显式字段**：Bluesky 条目自带点赞/转发/回复/引用数，写进 `metadata` 并附在正文末尾给分析模型看；`min_likes` 在花钱调模型之前就把随手回复滤掉。Mastodon / Reddit 的 RSS 没有互动字段，只能退化成「按时间 + 关键词过滤」。
- **社交渠道只作线索**：`bsky:` / `reddit:` 抓来的东西一律是 `social` 档（见「出处可信度分级」），在看板的「未证实线索」区、日报文末线索区出现，永不进热点、印证或发布方统计。它们的价值是「值得去查」，不是「已经证实」。
- **不做灰区抓取**：不调 X 的非官方端点，也不扒别人站点的 HTML 充当下游。真要 X 原生时间线，正解是付费档或自带 cookie 的自建 RSSHub，那是另一套边界（要处理凭据与封号风险），本项目不提供。

加 Bluesky 账号前先验证 handle 能解析且账号活跃（不活跃的账号留在列表里只会白耗一次请求，`karpathy.bsky.social` 就是例子——最后一条停在 2023 年）：

```bash
curl -s "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed?actor=<handle>&limit=1&filter=posts_no_replies" \
  | python3 -c "import json,sys; p=json.load(sys.stdin)['feed'][0]['post']; print(p['record']['createdAt'], p['likeCount'], p['record']['text'][:60])"
```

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

### 人工审批门（可选）

默认流水线一路跑完。设 `REQUIRE_APPROVAL=true` 后，运行会在**分析节点之前**暂停：采集、规范化、过滤已经完成并写入检查点，但不会调用模型，也不会写事件和日报。

```bash
REQUIRE_APPROVAL=true airadar run
airadar resume <run_id> --approve                  # 批准：继续进入分析
airadar resume <run_id> --reject --note "今天先不看"  # 拒绝：到此结束，什么都不写
```

也可以在看板「运维」页的待审批行上点「批准并分析」/「拒绝」，或直接调接口：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/runs/<run_id>/approval \
  -H 'content-type: application/json' -d '{"approved": true, "note": "..."}'
```

- 暂停用的是 LangGraph `interrupt()`，状态存在检查点里：进程重启后仍停在原地，等待期间不占算力。
- `POST /runs/{id}/resume` 对暂停中的运行返回 **409**，不会隐式继续——否则审批门等于没有。
- 拒绝会让运行在分析前走到 `END`，`runs` 表记为 `rejected`；已采集的文章不落库，也不生成日报。
- `airadar schedule` / systemd timer 在存在待审批运行时**跳过整轮**，不会每个周期重复采集；处理完审批后下一轮恢复正常。
- 决策（批准/拒绝、备注、候选数与来源预览）记在运行的 `stats.approval` 里，运维页的运行记录可以追溯。

## 6. Start the API

```bash
airadar serve --host 0.0.0.0 --port 8000
```

默认只绑 `127.0.0.1`（`API_HOST` 可改）。要在别的机器上看，先设 `API_TOKEN`：没设令牌时 CLI 会打印警告，等于把无鉴权的 API 与看板开放到网络上；跨机器访问仍优先用 SSH 隧道或反向代理。

打开 `http://127.0.0.1:8000/docs`。

下表除 `/api/v1/health` 之外，配置了令牌（`API_TOKEN` 或 `USERS_CONFIG` 里的用户令牌）后都要带令牌；写操作（POST）还需要 operator/admin 角色：

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Database and record counts |
| GET | `/api/v1/whoami` | Which principal the caller's token maps to (`{name, role}`) |
| GET | `/api/v1/articles?limit=50&offset=0` | Recent articles, paged (`total` reports the full count) |
| GET | `/api/v1/events?limit=50&offset=0&sort=importance\|recent&q=&category=&tier=` | Ranked events, or newest first for the timeline; paged with `total`. Filters run server-side over the whole library: `q` matches title/summary (LIKE wildcards stay literal), `category` an exact bucket, `tier` either a gate (`trusted` = 官方一手 + 权威媒体, `unverified` = everything else) or one exact tier (`primary`/`authoritative`/`social`/`aggregator`/`unknown`); anything else is a **422**. The response carries `categories` and `tiers` facets — counts that follow `q` but ignore the dimension they describe, so the chip rows never collapse |
| GET | `/api/v1/stream` | SSE: one `update` frame when dashboard data changed (poll interval `STREAM_POLL_SECONDS`) |
| GET | `/api/v1/runs?limit=20` | Recent execution history |
| GET | `/api/v1/briefs?limit=20` | Daily brief index |
| GET | `/api/v1/briefs/latest` | Latest daily brief (markdown + payload) |
| GET | `/api/v1/briefs/{brief_date}` | One brief by date label |
| GET | `/api/v1/evaluation` | Latest `scripts/evaluate.py` report for the 评测 tab (`available: false` until it is generated) |
| POST | `/api/v1/runs` | Trigger one collection and analysis run |
| GET | `/api/v1/runs/unfinished` | Runs that never recorded an end: crashed, or paused for approval (each carries its `stats.approval` preview) |
| POST | `/api/v1/runs/{run_id}/resume` | Resume a crashed run from its checkpoint; **409** if it is paused for approval |
| POST | `/api/v1/runs/{run_id}/approval` | Approve (`{"approved": true}`, the default) or reject a paused run; approving continues it inside the request |
| GET | `/api/v1/sources/health` | Per-source counters, latency and the backoff decision |
| POST | `/api/v1/sources/reset?source_id=` | Clear one source's counters (or all, when omitted) |

### 访问令牌、用户角色与跨站写防护

```bash
# 生成一个 operator 令牌，写进 .env（API_TOKEN=...）后重启服务
python -c "import secrets; print(secrets.token_urlsafe(32))"
# 要给同事发只读令牌：复制 configs/users.example.yaml 为 configs/users.yaml，每人一行
```

- `API_TOKEN` 是 **operator 令牌**（相当于 `role: admin`），它不会被下面的用户文件替代。`configs/users.yaml`（`USERS_CONFIG` 可改路径）在它之下追加**具名令牌**：`role: viewer` 能读全部数据但任何写操作都 403（运行、审批、恢复、重置都不行）；`role: admin` 与 operator 权限相同，只是审批记录里会留下名字。`role` 不写默认 viewer。
- 用户文件**没有就是没有**（只剩 `API_TOKEN`）；但格式错误、role 拼错、令牌或名字重复都会让 API 直接拒绝请求（fail closed），而不是静默忽略后放行——配置写错时悄悄改变"谁能写"比报错危险。文件实时读取（缓存键含 mtime），改完不用重启。`GET /api/v1/whoami` 告诉你手里的令牌是谁、什么角色，看板据此把「立即运行一次」等按钮换成只读提示。
- 令牌是**共享密钥**，不是账号体系：没有登录、会话或过期，`whoami` 只认令牌本身。审计粒度到"哪个具名令牌"（审批记录里的 `actor`；CLI 决策记 `cli`，operator 记 `operator`），不到"哪个人坐在那台机器前"。
- 两种请求头都认：`Authorization: Bearer <token>`（curl、脚本）或 `X-API-Token: <token>`；`/docs` 右上角的 Authorize 框填的就是它。
- 不要令牌的只有：`/api/v1/health`（给监控探针，顺带返回 `auth_required` 告诉看板要不要弹令牌框）、看板静态文件本身（`/`、`/styles.css`、`/app.js` 等，页面里没有数据）、`/docs` 与 `/openapi.json`（描述接口，不含数据）。
- 判定写在中间件里、按 `/api/` 前缀生效（`app/api/security.py`）：以后新增的接口自动被覆盖，不存在"忘了加鉴权"这条路；规则与绕过用例都在 `tests/test_api_security.py`。
- 跨站写请求一律 403，**即使没配令牌**：浏览器只会藏起响应，不会挡住请求，同一局域网里的任意网页都能对你的 `POST /api/v1/runs` 发请求，而每次运行都要烧本地推理。判定看 `Sec-Fetch-Site` / `Origin` / `Referer`；没有这些标记的客户端（curl、脚本、监控）不受影响。viewer 令牌的写请求同样是 403（在跨站判定之后、路由之前拒绝，所以不会出现"先 404 再发现没权限"）。
- 反向代理要把原始 Host 传进来（`proxy_set_header Host $host;`，或转发 `X-Forwarded-Host`），否则 https 的 `Origin` 跟内网 http 地址比对会被判成跨站而 403。
- 看板遇到 401 会显示令牌输入框，令牌只存在这台浏览器的 `localStorage`；换浏览器或清站点数据后要重新输入。

### Dashboard

`airadar serve` also serves a single-page dashboard at `http://127.0.0.1:8000/` (the API stays under `/api/v1`, docs at `/docs`):

| 标签页 | 内容 |
|---|---|
| 事件时间线 | 按 `last_seen` 分组的事件卡（版式参考 [AIHOT](https://aihot.news/)，本地实现不引入其依赖）：中文日期左轨（「11月09日 周一 · N 条」）带当日最高信号强度圆点、右侧大号评分数字 + 5 级信号计、行首时间与发布方域名、**出处 tier chip**（官方一手 / 权威媒体 / 社交转述 / 聚合农场 / 未知出处，颜色区分可信与不可信）+ **可信发布方**chip（只数可信、非转载的证据链）与透明总发布方数、展开后的证据链（每篇文章带自己的 tier chip 与域名、该事件下的文章链接与模型给出的判断理由）。工具栏：搜索框 + 分段排序按钮 + 分类 chips + **出处筛选行**（全部 / 可信 / 五个 tier）；两类 chips 的计数都来自**服务端 facet**（跟随搜索、忽略已选维度、覆盖全库，选中一个后其余 chips 不塌缩；五个 tier 的计数之和恒等于库内总数）。默认视图顶部有「当前热点」Top 5，**只收官方一手与权威媒体**（热度 = 信号强度 × 可信发布方加成，展示为 0–100 整数，悬停说明构成——信号强度、加成倍数、可信发布方数；并列热度按发布方数 → 信号强度 → 时间定序；事件标题为模型生成的中文标题，产品名与版本号保留原文，原始标题保留在证据链里；点击跳转到对应事件卡并闪烁定位）；不可信的事件不进热点，改列在下方「未证实线索」折叠区（标出各自的 tier，默认收起）。搜索与分类、出处都在**服务端**执行、覆盖全库（`total` 为筛选后总数，工具栏显示「匹配 X / 库内 Y」，查询期间有搜索 spinner，响应带 epoch 防护——慢的旧响应不会覆盖快的新响应）；「按重要性」模式平铺排名（#1…），不再按日期分组；时间线一次最多加载 500 条（与 API 上限一致，「加载更多」到顶后提示改用搜索/分类收窄），自动刷新保持已展开的窗口 |
| 日报 | 按日期切换历史日报，渲染 brief 的 Markdown（转义优先的内置渲染器，不引入第三方 Markdown 库）：趋势综述 + 热点事件（只有可信出处，标题行标出 tier 与可信发布方域名）+ 文末「未证实线索」区 |
| LLM 用量 | 各次运行的调用数、失败数、prompt/completion token、模型总耗时与最长单次耗时，点击一行看 `by_purpose` 构成 |
| 评测 | 读 `eval/report.md.json`：数据集规模、关键词过滤阈值扫描、标题/语义聚类扫描（生产行高亮）、生产配置端到端 P/R/F1、跨运行事件接续（历史事件 → 当前运行）的成对 P/R/F1 与漏合并/误合并明细、出处可信度分级的准确率与逐档混淆矩阵、误留文章与合并对明细；报告未生成时显示生成命令 |
| 运维 | 未完成运行的审批（批准/拒绝）与「从断点恢复」、信源健康表（状态、连续失败、平均延迟、退避剩余时间、「立即重试」）、最近运行列表、「立即运行一次」 |

页面顶部会在有待审批运行、未完成运行或信源退避时给出提示条；服务端设了 `API_TOKEN` 或 `configs/users.yaml` 时，页面顶部还会出现令牌输入框（`/api/v1/health` 告诉它需要令牌），保存后所有请求都带上 `Authorization` 头。看板还会调 `GET /api/v1/whoami` 确认手里的令牌是谁：operator/admin 令牌在右上角显示「operator · 操作者」，viewer 令牌显示「名字 · 只读」并把「立即运行一次」「批准/拒绝」「从断点恢复」「立即重试」换成只读提示（服务端本来就会 403，隐藏只是少踩一次错误）。所有数据来自上表接口，读写操作（审批、恢复、重置、立即运行）都需要确认后才发出。

`web/` 是纯静态文件：`index.html` + `app.js` + `markdown.js` + `styles.css`，加 `web/vendor/vue.global.prod.js`（Vue 3.5.13，MIT，许可证同目录）。没有 Node/npm 构建步骤，也不需要外网；改动 `web/` 后刷新页面即可生效。所有看板静态资源都带 `Cache-Control: no-cache`（配合 ETag 的 304 很便宜）：浏览器每次都重新校验，杜绝「新 HTML + 旧 app.js」的混版白屏。页面自带启动级自诊断：脚本级错误、未处理拒绝、Vue 渲染错误（生产构建会吞掉这些错误并把页面留成空白）、以及 HTML 与 JS 的 `BUILD` 版本戳交叉核对，任何一项命中都会在页顶显示红色横幅说明原因和处置（强制刷新），不会留下无声白屏。顶栏有显示主题按钮，循环「深色 → 跟随系统 → 浅色」（存 `localStorage`，在 Vue 挂载前应用到 `<html data-theme>`，不闪白）；浅色主题只替换 CSS 变量令牌，组件规则零分支，离线约束不变。渲染是纵深防御的：Markdown 渲染器转义优先、只把 http(s) 目标变成链接；证据链里的文章地址同样过 scheme 白名单（非 http(s) 渲染为不可点的警示文本）——即使数据库被手滑注入了 `javascript:` 地址，面板也不提供可点的攻击面。评分 0 的事件信号计全空、当日无信号的圆点中性灰：面板不用「看起来正常」的颜色粉饰没有信号的数据。

## 7. Daily brief and scheduling

Every pipeline run regenerates today's Chinese daily brief (`briefs` table, one row per date, upserted). Structure: a header line (window, trusted event count, `多源印证`, trusted publisher/domain counts, and the unverified-lead count), the trend commentary, `## 热点事件` (**only `primary`/`authoritative` events**, each labelled with its tier and its verified publishers), then `## 未证实线索` (the top `BRIEF_MAX_LEADS` events below the gate, tier-labelled, with a standing note that they count toward nothing). With no trusted event in the window the hot section keeps an explicit placeholder instead of silently going empty, and `BRIEF_MAX_LEADS=0` drops the lead section while the header still reports how many there were.

The trend commentary is written by Qwen when `LLM_ENABLED=true`, and by deterministic rules otherwise; a failed model call falls back to rules and is recorded in the run's `errors`, never losing the brief itself.

Run the pipeline on a fixed interval with the built-in scheduler:

```bash
airadar schedule   # one run every SCHEDULE_INTERVAL_MINUTES; SIGINT/SIGTERM stop it cleanly
```

本机部署推荐 systemd timer（见第 9 节）；内置 `airadar schedule` 适合手动长跑或前台观察。**两者不要同时开**，否则会并发跑流水线。

### 自动更新失败时你会看到什么（数据新鲜度看门狗）

自动采集有一个特殊的失效形态：**库里没有新行，看起来却和「今天没什么新闻」一模一样**。本部署就吃过这个亏——timer 每 6 小时照常触发，但 service 因为 `ProtectHome=true` 找不到 venv 解释器，连续四天以 `status=203/EXEC` 失败，而看板一直安静地展示最后一次成功运行的数据。所以「最近一次成功运行距今多久」被做成了一等数据（`app/freshness.py`）：

- **判定在服务端**：`GET /api/v1/health` 的 `freshness` 字段给出 `state`（`ok` / `stale` / `never_ran`）、`age_hours`、`max_age_hours`、`last_finished_at`、`last_run_errors`、`unfinished_runs` 和一句中文结论。阈值是 `DATA_FRESHNESS_HOURS`（默认 8 小时，必须大于调度间隔，否则正常的间隔会被误报成故障）。
- **看板每个页签都显示**：正常时是一行灰字「数据新鲜度：最近一次成功运行在 2.4 小时前（阈值 8 小时）」；越界时变红色横幅，并直接给出下一步命令（`systemctl status airadar-run.timer` / `journalctl -u airadar-run.service`）。
- **CLI 把它放在第一行**：`airadar sources` 先报新鲜度，再列各信源计数——「今天到底跑没跑」比「某个源在退避」更是操作员需要的第一答案。
- 只有**已完成**的运行算一次交付（`completed` 与 `completed_with_errors` 都算，后者表示数据到手、只是部分信源失败）；正在执行或停在审批门的运行不会假装成交付，而是作为 `unfinished_runs` 解释当前间隔。

## 8. Tests

```bash
pytest -q
```

`.github/workflows/ci.yml` 在每次 push / PR 上跑两件事：`ruff check app/ scripts/ tests/`，以及 `pytest -q -rs`（Python 3.11 与 3.12 各一遍，`requires-python >= 3.11`，本部署跑的是 3.12）。测试本身不需要网络与模型端点（`tests/conftest.py` 关掉 `.env` 加载并把 LLM/嵌入/代理全部置空），所以 CI 里可以直接跑；`pip install -e ".[dev]"` 就是本地那条命令。

一个刻意加的闸门：**CI 里不允许任何测试被跳过**。这套测试只有在缺 node 或缺 sqlite-vec 时才会 skip，而 CI 两个都装（node 用 22，与本部署的 v22.18.0 一致；node 20 已 EOL），所以一旦出现 `SKIPPED` 就说明 runner 与文档声称的覆盖面不一致——红掉，去修 runner，而不是放宽断言。这个闸门本身用一条人为 `skip` 的测试验证过它会报错（不是只验证绿的那条路）。

`scripts/dashboard_render_check.mjs`（jsdom 渲染检查）**不在 CI 里**：它需要运行中的 `airadar serve` 与有数据的库，属于本地/开发期检查。私有仓库的 Actions 有每月免费 Linux 分钟数（Free 档 2 000 分钟），所以 `push` 只在 `main` 上触发，开了 PR 的分支不会每次 push 都跑两遍；同一分支上后到的运行会取消前一个（`concurrency`）。

299 个测试覆盖：URL 规范化与去重、可注册域名解析（PSL 精确/通配/例外规则、IDN、私有后缀）、发布方归属映射（配置校验、域名/URL 归一化、按 owner 重算事件独立信源数）、**出处可信度分级**（域名名单/社交适配器/正文外链降档/转述标记只加 flag 的判定顺序、镜像映射回原站、同一域名写进两档时报错、名单缺失等于全部不可溯源、Hacker News 只是发现渠道不是发布方、事件的 tier 取成员最可信档、可信发布方按 owner 去重且正文完全相同的跨域转载只算 1 条链、社交与农场永远抬不高印证数、历史事件合并时 tier/flags 取并集不降级）、一次性回填存量文章与事件（`backfill-evidence`，含 `--dry-run` 不写库、评分列同步重算、成员被清空的孤儿事件保持原分）、**退役信源的遗留清理**（不带 `--source` 时只审计不改库、判据取自 `build_sources` 实例化出的适配器 id、`--dry-run` 不写库、文章连同嵌入删除、成员清空的事件连同事件向量删除、仍有成员的事件按剩余成员重算域名/发布方/印证/tier/评分而标题不回退、`feed_overrides` 与 `source_health` 一并清除、仍在配置里的 id 需要 `--force`）、关键词过滤（词边界）、SSRF 守卫与 RSS 传输（手动重定向、逐跳校验、跳数上限、同主机限速）、per-source RSS 备用地址（主地址失败才依次尝试、私有备用地址在请求前被守卫拒绝、主备相同时行为与无备用一致、文章身份不因镜像抓取而漂移）、重定向自愈（feed_overrides 只从「主地址出发的成功抓取」学习、直连恢复即遗忘、改配置后旧学习失效、reset 一并清除、健康接口与看板的 `redirect_override` 展示）、六种信源解析与配置错误隔离、RSS 的 `max_items` 只保留最新 N 条（上限不触发时保持 feed 原顺序、0/负值等于不设上限）、无标题条目从正文派生标题（微博客 feed 的 `<title>` 是空的，旧代码会整源静默丢掉）、Bluesky 信源（互动计数同时进 `metadata` 与分析正文、转发条目按记录类型跳过、`min_likes` 过滤、handle/参数校验、`collect` 配置接线、**信源身份取配置里的时间线而不是发帖人 handle**——getAuthorFeed 会返回别人发的帖子，按发帖人派生 id 会凭空造出配置里没有的 source id）、中文事件标题链路（分析 JSON 契约携带 `title_zh`、事件优先采用中文标题、复用旧文章合并事件时标题不回退为英文）、嵌入语义链接与阈值判定（含多轮链接、历史链接在运行内合并后的索引重映射、簇与历史事件索引空间不串扰、版本号冲突在自动与复核两个通道都被确定性否决、不问模型、老文章再次被抓取时按「文章归属」反查超出接续窗口的老事件并回链，不再产生重复事件）、sqlite-vec 事件向量索引（KNN、时间窗、懒回填、删除清理、JSON 回退）、日报渲染与存储（可信事件与未证实线索分区、线索条数上限、没有可信事件时仍留占位说明）、每次运行的 LLM 用量统计、检查点断点续跑（含模拟崩溃后 collect 不重跑）、人工审批门（暂停/批准/拒绝、拒绝不落库、暂停运行不被隐式恢复、API 与 CLI 决策路径）、信源健康计数与退避、**数据新鲜度看门狗**（两种时间戳列格式归一化后才是真正最新的一次运行、没有任何成功运行是独立状态、正在执行/审批门挂起不算交付、`completed_with_errors` 算交付但带出错误数、越界时给出下一步命令、阈值来自配置并且默认值容忍一个调度间隔、health 接口带出 freshness、`airadar sources` 第一行就是新鲜度）、看板静态资源与相关接口（含转义优先的 Markdown 渲染器、静态资源 no-cache 防混版白屏、HTML 与 JS 的 BUILD 版本戳同步）、评测报告接口（缺失/损坏/非对象/令牌保护）与评测页、API 令牌鉴权与跨站写防护（含"后加的接口也被中间件覆盖"、per-user 令牌的角色：viewer 读全部/写全部 403、users.yaml 格式错误 fail closed、`whoami` 映射、只有用户令牌时 API 同样受保护）、事件与文章的分页（tie-break 全序保证窗口不丢不重、`total` 正确）、事件搜索的服务端全库过滤（q/category/tier、LIKE 通配符按字面匹配、`total` 为筛选后计数并另报库内总数、`tier` 支持 `trusted`/`unverified` 两档门槛与五个精确档、拼错是 422 而不是空列表、分类与出处两组 facet 各自跟随其它筛选且覆盖全库——选中一个后 chips 行不塌缩、没有 tier 字段的旧 payload 算 `unknown` 而不是消失）、SSE 变更流（基线帧、变化推送、令牌保护、fingerprint 随运行/日报移动且稳定时不变）、`FETCH_PROXY` 只作用于信源抓取（默认真连、代理参数贯通到真实信源代码路径、模型/嵌入客户端永不走代理的静态不变量）、测试与部署 `.env` 的隔离（测试进程从不读 `.env`，鉴权/代理/绑定地址按测试自己声明）、评测脚本的指标数学（含跨运行接续测量与出处分级的混淆矩阵数学）与评测集结构校验（含 cross_run 切分、`evidence_tiers` 的档位合法性）（装了 node 时看板检查直接执行）。

看板还有一份可选的浏览器级渲染检查（jsdom 挂载真实 Vue 组件，打到运行中的服务，只发 GET）：

```bash
airadar serve --port 8000 &      # 先起服务
npm i jsdom                      # 仅开发检查，不是项目依赖
node scripts/dashboard_render_check.mjs http://127.0.0.1:8000
# 服务端设了 API_TOKEN 或用户令牌时，把令牌喂给检查（它会写进 jsdom 的 localStorage，跟真实页面一样）
DASHBOARD_TOKEN=xxx DASHBOARD_EXPECT_ROLE=admin node scripts/dashboard_render_check.mjs http://127.0.0.1:8000
# 用 viewer 令牌跑，改验只读看板（见下）
DASHBOARD_TOKEN=<viewer令牌> DASHBOARD_EXPECT_ROLE=viewer node scripts/dashboard_render_check.mjs http://127.0.0.1:8000
```
它在真实数据上验证 57 项基础行为：事件卡与按天分组、排序/分类/搜索联动、**数据新鲜度行**（DOM 样式类与文案跟随 `/health` 的 `stale` 判定、tooltip 里的阈值等于服务端配置值——所以库里数据新不新都不影响断言）、**出处 chips**（事件卡上的 tier 与可信发布方、筛选行的 7 个 chip、五个精确档的 facet 之和等于库内总数）、**「可信」筛选真的只留官方一手与权威媒体**（筛选时热点榜与线索区隐藏，取消后恢复）、**「未证实线索」折叠区**（每行带自己的 tier）、热点榜标题写明「按信号强度 × 可信发布方」、证据链展开、SSE 自动刷新角标、分页按钮与库内事件总数的一致性（装得下就不出现）、日报渲染、LLM 用量表与 `by_purpose` 明细、评测页的汇总卡/四张表（三张扫描 + 出处分级混淆矩阵）/生产行高亮/跨运行接续区块（报告里有 `cross_run` 时验卡片，没有时验提示文案；有 `evidence` 时验准确率卡与「只高亮一致格」，没有时验提示文案）、信源状态、运维页空闲时按钮可用、operator 令牌的操作者角标；若当前有停在审批门的运行，再加验「批准并分析」/「拒绝」按钮（共 59 项）。`DASHBOARD_EXPECT_ROLE=viewer` 改验只读看板：运维区两项换成 4 项——「立即运行一次」与「立即重试」消失、只读提示与「只读」角标出现（共 60 项）。没装 jsdom 时会直接提示并退出码 2。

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
- 单元默认把 API 绑在 `127.0.0.1`；要从别的机器看看板，优先 SSH 隧道（`ssh -L 8000:127.0.0.1:8000 <host>`）。真要绑到网卡地址（`API_HOST=0.0.0.0`）之前，先在 `EnvironmentFile` 指向的 `.env` 里写 `API_TOKEN=`（单元已经加载它），否则 `POST /api/v1/runs` 谁都能触发本地推理；跨站写防护默认就生效，跟令牌无关。公网暴露还要自己加 TLS 与速率限制。
- 单元带 `ProtectSystem=strict` + `ReadWritePaths=<repo>/data`，进程只能写数据目录。如果你的仓库路径不是 `/opt/ai-intelligence-radar`，`WorkingDirectory`、`EnvironmentFile`、`ExecStart`、`ReadWritePaths` 都要同步改。
- 崩溃后的恢复：`sudo -u radar /opt/ai-intelligence-radar/.venv/bin/airadar resume`（每次运行都是检查点线程，未完成运行会留在 `runs` 表里）。
- 若在 `.env` 里设了 `REQUIRE_APPROVAL=true`，timer 触发的运行会停在分析前等待审批；在有人处理之前，后续 timer 轮次会跳过采集。看板默认只在 `127.0.0.1`，用 SSH 隧道打开「运维」页审批，或在服务器上 `airadar resume <run_id> --approve`。
- 升级后一次性回填：分析节点现在输出 `title_zh`（中文事件标题）。启用前入库的事件/文章仍是英文标题，跑一次 `.venv/bin/python scripts/backfill_zh_titles.py`（可先 `--dry-run`）用本地模型补齐；只改 `title`/`title_zh` 展示字段，不动文章向量。
- 排障：timer 到点但 `runs` 表没有新行、journal 里 `status=203/EXEC`——这是单元的 `ProtectHome=true` 把 venv 的解释器藏了（uv 管理的 Python 在 `~/.local/share/uv/`，`ExecStart` 执行时找不到）。删掉那一行即可（本仓库的 `deploy/systemd/` 单元里已注明）。这种情况现在不必靠翻 journal 才发现：看板的**数据新鲜度**横幅（第 7 节）会在最后一次成功运行超过 `DATA_FRESHNESS_HOURS` 时直接报警。
- 若历史上出现过「同一文章挂在多个事件」「同一故事两条事件」（语义通道早期缺版本号守护、老事件出窗后被重建）：先备份 `data/radar.db`，跑 `.venv/bin/python scripts/split_mislinked_events.py`（先 `--dry-run`）修复归属、删除重复事件并重算事件向量。

## 10. 过滤与聚类质量评测（精确率 / 召回率）

评测跑的是流水线**同一批函数**（`rule_relevance`、`_title_clusters`、`_semantic_link`），所以阈值是测量出来的，不是猜的。

```bash
.venv/bin/python scripts/build_eval_dataset.py --ids-from eval/dataset.yaml   # 冻结快照：沿用已判定过的文章集
.venv/bin/python scripts/build_eval_dataset.py         # labels.yaml + 当前库最新 N 篇 -> eval/dataset.yaml
.venv/bin/python scripts/evaluate.py --llm             # 阈值扫描 + 真实模型复核 -> eval/report.md
.venv/bin/python scripts/evaluate.py --no-embedding    # 只看过滤与标题通道（完全离线，不连模型）
```

评测集必须是**冻结快照**，不是「库里最新的 N 篇」：库一直在长，如果每轮重挑文章，上一轮没判定过的文章会被当成正类，指标涨跌就分不清是代码变了还是语料变了。`--ids-from` 把文章集固定为「旧快照的 id ∪ `labels.yaml` 引用的 id」，只有新增标注时才会长大（117 → 127 就是 `evidence_tiers` 新增 13 篇造成的）。

三个文件分工明确：

| 文件 | 作用 |
|---|---|
| `eval/labels.yaml` | 唯一手写判定层：哪些不相关、同事件组、困难负例、构造副本、`cross_run` 历史/当前切分、`evidence_tiers`（14 篇文章的出处档位）。判定标准写在文件头（`criteria` 与 `evidence_criteria`） |
| `eval/dataset.yaml` | 生成物：按 id 从数据库**原样复制**正文/URL/信源，再加构造副本；自包含，评测时不连库 |
| `eval/report.md` | 测量输出（同名 `.json` 是原始数据，给回归对比与看板读取用） |

看板「评测」页直接读这份 `eval/report.md.json`（`GET /api/v1/evaluation`）：过滤/标题/语义三张阈值扫描表、生产行与端到端 P/R/F1、跨运行接续区块、出处分级的准确率卡与混淆矩阵（只有对角格上色），以及每一类误合并/漏合并的明细（含「未标注却被合并」那类 FP）；报告还没生成时页面会显示 `scripts/evaluate.py` 的生成命令。标签的 `待人工复核` 提示也会显示在页面上，避免把基线数字当成最终质量结论。

数据集：127 篇 = 114 篇真实快照 + 13 篇**构造的跨源副本**（同一事件换成别的发布方视角／中文标题，域名一律 `*.example.*`）。第二次采集运行把 3 组**真实跨链路重复**带进了库里（同一 GitHub release 被 RSS 与 GitHub 适配器各取一次），但只靠真实数据仍测不出改写召回，构造副本仍是必需的。规模：14 个同事件组 → 18 个必须合并的对；12 个困难负例（相邻版本、兄弟包、跨包）明确禁止合并。另有手工 `cross_run` 切分：17 篇划成历史、21 篇划成当前（两组互斥），跨侧必须接续的对 16 个，单独测「新文章接到已存历史事件」这条链路——评测器会把历史侧先落进一个临时库、建好事件向量，再对当前侧跑生产的 `_semantic_link`。出处分级另有 14 篇标注（五个档位都有覆盖），只标在数据集里、不参与相关性与聚类判定。

### 关键词过滤（正类 = 人工判定应跟踪）

| `MIN_RELEVANCE_SCORE` | 保留 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|
| 0.20 **（生产）** | 127 | 0.898 | 1.000 | 0.946 |
| 0.30 | 90 | 0.900 | 0.711 | 0.794 |
| 0.50 | 68 | 0.971 | 0.579 | 0.725 |
| 0.90 | 19 | 0.947 | 0.158 | 0.271 |

结论：0.2 是 F1 峰值，收紧到 0.5 只少留 11 篇噪声却砍掉 48 篇相关文章 —— 过滤是**故意的召回优先闸门**，精度由后面的重要度排序与日报 Top-15 提供。留在闸门里的 13 篇噪声几乎全是非 LLM 的 ML 论文（视觉、机器人、临床、HCI）外加两条 HN 闲聊/软文，加黑名单词是打地鼠，不做。

### 事件聚类（成对判定：同事件组的两篇必须同簇）

标题通道（阈值扫描，误合并对数）：0.60→1、0.78（生产）→0、0.95→0；0.78 下召回只有 0.333（18 对里 6 对标题就能对上），剩下的靠语义通道。修复前同一批数据在 0.78 下有 **16 对误合并**，其中 6 对正是困难负例（`langgraph-sdk==0.4.13` vs `0.4.12` 标题相似度 0.95）。

语义通道（`SEMANTIC_REVIEW_THRESHOLD=0.65`，含真实模型复核）：

| `SEMANTIC_AUTO_THRESHOLD` | 自动链接 | 询问模型 | 模型判定链接 | 簇数 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|---|---|---|
| 0.80 | 9 | 15 | 0 | 112 | 0.938 | 0.833 | 0.882 |
| 0.90 | 6 | 18 | 3 | 112 | 0.938 | 0.833 | 0.882 |
| 0.95 | 0 | 24 | 9 | 112 | 0.938 | 0.833 | 0.882 |
| 0.98 **（生产）** | 0 | 24 | 9 | 112 | **0.938** | **0.833** | **0.882** |

读法：生产配置下 18 个必须合并的对里 **9 对由模型复核判定链接**（盲链接 0 对；询问 24 对、否决 15 对），端到端 0.938 / 0.833（TP 15 / FP 1 / FN 3）。FN 3 全是同一个 vLLM 0.33.0 的三篇（GitHub release、中文报道、英文报道）互相没接上；FP 1 是一对**没有标注**的合并——报告现在会把这种对连同困难负例一起列出，不再是「FP 1、明细 0 行」。

**这份冻结集分辨不出自动阈值取什么值**：0.80→1.01 全程 P/R 不变，因为落在 0.80–0.98 复核带里的正好就是模型也接受的那 9 对。先前在 117 篇快照上测到的「降到 0.80 精确率掉到 0.486（19 对误合并）」在这份集上复现不出来——冻结集里没有足够的相邻版本近重复去压这一段。所以 0.98 这个「高到几乎不自动链接」的取值靠的是当时那组测量加版本冲突否决规则（`VERSION_RE`），它目前**没有回归保护**：要让它可回归，得往 `hard_negatives` 里补相邻版本／兄弟包的向量近重复对。

### 跨运行事件接续（历史事件 → 当前运行）

`cross_run` 切分单独测生产的历史接续链路：17 篇历史文章先落成 17 个事件（含事件向量入 sqlite-vec 索引），再让 21 篇当前文章走真实的 `_semantic_link` 接入。结果：**跨侧成对精确率 1.000、召回率 0.938、F1 0.968（16 对里接上 15 对、误并 0）**，其中向量自动 3 对（≥0.98）、模型复核 11 对；漏掉的 1 对又是 vLLM 0.33.0（GitHub release 与中文报道），跟上面 FN 3 是同一个失效模式。评测把链接窗口放宽为 3650 天——评测集是固定快照，`EVENT_LINK_DAYS` 时效窗口只属于生产策略（生产运行里超过窗口的旧事件不参与接续，这部分未计分会）。

### 出处可信度分级（确定性规则，报告第 5 节）

这一节测的不是模型，是**规则与人工标注的一致率**：`labels.yaml` 的 `evidence_tiers` 给 14 篇代表性文章标档位（官方一手 5、权威媒体 1、社交转述 3、聚合/农场 4、未收录域名 1），`evaluate_evidence` 用生产同一份 `classify_article` 去判，再给逐档混淆矩阵。当前 **1.000（14/14）、错例 0**。

它真正的价值是**门槛会响**：`tests/test_evaluation.py` 有一条断言拿发布版 `configs/publishers.yaml` 把这 14 篇重判一遍，名单或规则任何一次改动让某篇改判，测试就失败并打印「期望 X，判成 Y（理由）」——名单和规则是分别演化的，正是在这里错位。同一文件里还有一条断言固定「报告里的 FP 数必须等于列出的误并对数」，防止指标再出现查不到明细的空白。

### 评测暴露并修掉的六个真实问题

| 问题（测得） | 修法 | 前 → 后 |
|---|---|---|
| 标题通道把相邻版本／兄弟包并成一个事件（16 对误合并，6 对是明确禁止的） | `_title_clusters` 比较标题里的版本号：两边都有版本号且不同 → 不合并（`VERSION_RE`） | 精确率 0.158 → 1.000，误合并 16 → 0 |
| 三源事件接不全：贪心匹配每轮每侧只留一个伙伴，第三个来源连问题都没被问 | 语义链接改为最多 `SEMANTIC_LINK_MAX_ROUNDS=2` 轮，每轮合并后重算质心，无链接即停 | 召回 0.857 → 1.000（真实运行：现网快照没有跨源重复，11 个复核对里 9 个判否、2 个是跨运行接续判是，符合预期） |
| `vLLM` 里的 `llm` 被词边界规则挡掉，3 篇 vLLM 报道过滤得分 0；关键词表没有中文术语 | `configs/sources.yaml` 补 `vllm`/`sglang`/`ollama`/`llama.cpp`/`multimodal`/`fine-tuning` 与中文术语 | 过滤召回 0.964 → 1.000，精确率不变 |
| 历史链接的键是**合并前**的簇下标：当前运行里两个簇随后合并，链接就指向错位/消失的旧下标，跨运行接续被静默丢掉（`cross_run` 扩充 + 专门回归测试暴露） | 每轮合并后用 `_merge_history_links` 按成员文章把链接搬到合并后的簇上 | 三源接续场景 0 → 1 个历史事件被正确续上（回归测试固定） |
| 贪心匹配在「当前簇 × 历史事件」两侧共用一个 taken 集：两个**不同列表**的下标相等就互相取消（vLLM、ShadowAI、Shibboleth、WorkflowArena 的候选都因此消失，跨侧召回 0.312） | `_greedy_pairs(..., distinct_sides=True)`：历史接续按各自列表分别去重（运行内匹配保持原语义） | 跨侧召回 0.312 → 1.000（16/16 对，误并 0） |
| 评测只有「相关性」和「聚类」两个轴，**没有任何指标能反映出处**：一条内容农场页面、一条转述它的 Mastodon 帖子和一条官方发布在热点榜上长得一样，`source_count` 还把前两者算成「独立信源」 | `app/evidence.py` 的确定性 `evidence_tier` + `publishers.yaml` 的 `evidence:` 名单；热点榜/日报只收可信档，印证只数可信非转载链；标准写进 `labels.yaml` 成为报告第 5 节 | 「独立信源」计数从可被农场刷高 → 只数可信链（现网：多源印证 0 个，这是诚实的空值而不是错误）；分级 14/14 有回归门 |

### 这套数字的边界（务必先看）

- 标签是我（agent）逐个判的，`labels.yaml` 里已标 `待人工复核`（相关性、同事件组、`evidence_tiers` 三套都是）；换人复核后数字可能变。
- 127 篇 / 18 个正对 + 16 个跨侧对 + 14 篇出处标注：这是**可回归的基线**，不是统计显著的质量保证；换语料或加信源后用 `--ids-from` 重跑 `build_eval_dataset.py` + `evaluate.py`（别丢掉已判定过的文章）。
- 构造副本的召回收益只在构造副本上可测（当前真实信源全是英文，中文关键词的真实收益无法验证；真实跨链路重复只有 3 组同 URL 拷贝）。
- 出处分级（第 5 节）只有 14 个样本，而且是**域名名单的一致率**，不是「真假判定」：它证明规则按名单可复现、改名单会被抓住，不证明可信层里的说法都对。名单覆盖率才是瓶颈——清理掉退役信源的 750 篇遗留后库里 763 篇文章：`primary` 602（几乎全是厂商官方博客/仓库 RSS）、`unknown` 71、`aggregator` 20、`authoritative` 只有 3 篇，所以「多源印证」在事件层仍是 0：绝大多数事件只有一个发布方，而名单里的权威媒体几乎没有 RSS 入口。
- 语义自动阈值（0.98）在当前冻结集上没有分辨力（见上面第 3 节的读法）；`SEMANTIC_AUTO_THRESHOLD` 想继续可回归，需要往评测集里补相邻版本的向量近重复对。
- 跨运行接续（第 4 节）已进同一套成对测量，但 `cross_run` 的历史/当前划分是手工挑的一组场景；链接窗口（3650 天）也是评测放宽，生产按 `EVENT_LINK_DAYS` 截断，旧事件过期不参与接续不计分。
- `--llm` 那一列不是逐位可复现的：复核判定来自本地模型，同一对材料两次跑可能给不同答案（去掉 `--llm` 后，过滤表与自动链接部分是可复现的，复核带按「不链接」计，是保守下界）。回归对比看 `eval/report.md.json` 的 TP/FP/FN 计数，别盯单个判定。

## Known limitations before production

1. Event clustering is two-stage: title-token similarity first, then embedding similarity plus model verification. The title pass is **version-aware**: two titles that both carry a release number and disagree about it are never merged, which removed all 16 measured false-merge pairs (6 of them labelled hard negatives, for example `langgraph-sdk==0.4.13` vs `0.4.12` at similarity 0.95). The rule is deliberately conservative — an article whose title names two different release numbers ("Claude 3.5 vs 3.7 compared") will not merge with either single-release story. Within-run semantic linking repeats at most `SEMANTIC_LINK_MAX_ROUNDS` rounds because greedy matching gives each cluster only one partner per round; a four-source story may still need more rounds. Event vectors are stored as JSON (the source of truth and the fallback scan) and mirrored into a sqlite-vec KNN index when the extension loads; the index is derived state and is backfilled from JSON on first use, so it can be deleted safely and a model/dimension change gets its own table. The JSON scan is comfortable up to a few thousand events; the index removes that in-process scan, but the corpus has not been load-tested beyond the current snapshot.
2. Publisher identity is a two-layer estimate, not verified entity resolution. `publisher_domain` resolves to the registrable domain (eTLD+1) with a vendored Public Suffix List snapshot, so subdomains of one site count once and private suffixes such as `github.io` keep user pages separate. `configs/publishers.yaml` then groups domains by owner, and that hand-maintained map decides the event's `source_count`; unlisted domains and syndicated copies on unrelated domains still count as independent, and the shipped map covers common AI vendors only. Events written before the map existed are not backfilled (new runs and merges recompute them), and platform domains are intentionally not folded into their corporate parent. Refresh the PSL snapshot from publicsuffix.org when TLD rules change.
3. Cross-run event continuity links a new cluster to a stored event by article-ID overlap or, when a story re-appears under a new URL, by embedding similarity to the stored event vector; both paths only see events last seen within `EVENT_LINK_DAYS`. A history link found before within-run merging is remapped when clusters merge, so it never points at a stale cluster index. Runs are checkpointed per node, so a resume is **at-least-once at node granularity**: the node that was executing when the process died re-runs from its start (the analysis and vector caches make that re-run cheap). An optional approval gate (`REQUIRE_APPROVAL`) pauses before analysis using LangGraph `interrupt()`; it is a single gate on one node (not a general multi-step approval workflow), and while a run waits the scheduler skips its tick rather than collecting again.
4. RSS feed URLs are checked before the request, and every redirect hop is revalidated (scheme allow-list, DNS-resolved address must be public) with the chain capped at `RSS_MAX_REDIRECTS`. The check is a pre-request DNS lookup, not a pinned connection, so a hostile resolver can still rebind between the check and the request; the other source adapters still let httpx follow redirects. Do not expose feed-URL submission to untrusted users yet.
5. The database schema is intentionally small; migrations and retention policies are not included yet.
6. The LLM fallback catches per-item errors and continues, but prompt-injection defenses and source-content trust boundaries need further hardening.
7. The API guards every `/api/*` endpoint except `/api/v1/health` with bearer tokens and refuses cross-site writes, but it is not an account system: `API_TOKEN` is the operator secret and `configs/users.yaml` adds named tokens under it (`role: viewer` reads everything, every mutation answers 403; `role: admin` matches the operator and records the name in approval audits). There is no login, session, expiry or per-endpoint authorization beyond that, and no rate limiting — `whoami` trusts the token itself, and "who approved this" is audited at token granularity, not human granularity. An empty `API_TOKEN` with no users file means "open to whoever can reach the socket" — fine on loopback, not on a shared network. Leaking a token is full read (or read/write) access, and rotating it means editing `.env`/`users.yaml`. A malformed users file fails closed (the API answers 500 until it is fixed). Public exposure still needs TLS, a reverse proxy that forwards `Host`, and rate limiting in front of it.
8. GitHub collection is unauthenticated by default (60 requests/hour per IP) and Reddit rejects many datacenter IP ranges, so those two classes may record isolation errors until `GITHUB_TOKEN` is set or the network changes. Collection stays correct in the meantime — the other sources still complete the run. Source health now makes this visible and stops the repeated timeouts from costing time (`airadar sources`). Measured on 2026-11-18 from this deployment, **no credential-free Reddit path works from this egress**: direct connections fail at the network layer, the proxy exit returns 404 for `hot.rss` and 429 for `new.rss`/`top.rss` (flipping between the two), `old.reddit.com/.rss` redirects to a login wall (`?reason=lor2`), and redlib mirrors are either 403/429 or serve a "Verifying your browser…" challenge with zero entries. The two `reddit_*` feeds therefore contribute nothing right now; the only free fixes are Reddit OAuth app credentials (free tier, requires signup — a new adapter) or dropping them. Their stored articles are all `social`, so nothing in the trusted tier depends on them.
9. The dashboard inherits limitation 7: there is no login of its own, it only holds your token in `localStorage`, and its buttons call the mutating endpoints (trigger a run, approve/reject a paused run, resume a run, reset a source). A viewer token hides those buttons, but the real refusal is server-side. The same-site guard stops a stranger's web page from firing them, but anyone holding an admin token can. Bind it to localhost or a private network. The timeline pages 200 events at a time (加载更多 appends the next window), and the SSE auto-refresh notices changes within `STREAM_POLL_SECONDS` (default 5s) — it is a change *signal*, not row-level push: each frame makes the dashboard re-fetch its usual JSON endpoints. Each open dashboard tab costs one long-lived connection and one cheap aggregate query per poll.
10. The keyword filter is a measured recall-first gate: precision 0.898 / recall 1.000 at `MIN_RELEVANCE_SCORE=0.2`, and the residual noise is mostly non-LLM ML papers from arXiv. Tightening the threshold is measurably worse overall (F1 0.946 → 0.725 at 0.5), so precision is expected to come from importance ranking and the brief's Top-15 cut rather than from the filter. The evaluation labels behind those numbers were written by an agent and are marked `待人工复核` in `eval/labels.yaml`.
11. Provenance tiering answers "where did this come from", not "is it true", and its ceiling is the **hand-maintained domain list**: on the current library only 3 articles reach `authoritative`, so `多源印证` (two independent trusted publishers) is legitimately 0 — the boost and the badge stay empty until more first-party/press feeds are added. Three operational sharp edges: changing `evidence:` only affects future runs (`airadar backfill-evidence` rewrites stored rows, including the `importance_score` column); a run that started **before** the tiering code landed will re-persist its own pre-tiering payloads when it finishes after the backfill, quietly un-stamping rows — re-run the backfill once no old-code run is in flight; and removing a feed from `configs/sources.yaml` does **not** remove what it collected, so its articles keep counting until `airadar retire` deletes them (750 rows in this project's case, mostly content-farm aggregations that dominated the `aggregator` tier). Tier labels in `eval/labels.yaml` (14 articles) are also `待人工复核`.

## Optional settings

| Variable | Default | Purpose |
|---|---|---|
| `DASHBOARD_DIR` | `web` | Static dashboard directory served at `/`; set to a missing directory to disable the dashboard |
| `STREAM_POLL_SECONDS` | `5` | How often `/api/v1/stream` re-checks the database fingerprint (dashboard auto-refresh freshness; clamped to ≥0.5s) |
| `PUBLISHERS_CONFIG` | `configs/publishers.yaml` | Domain → owner map used for independent-publisher counts; a missing file means every registrable domain is its own publisher |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | Default bind for `airadar serve` (loopback: keep it there unless you set a token) |
| `API_TOKEN` | *(empty)* | Operator bearer token for every `/api/*` endpoint except `/api/v1/health`. Empty means open to whoever can reach the socket; cross-site writes are refused either way |
| `USERS_CONFIG` | `configs/users.yaml` | Named per-user tokens under `API_TOKEN`: `role: viewer` reads everything but cannot mutate, `role: admin` matches the operator. Missing file = operator token only; a malformed file fails the API closed (see `configs/users.example.yaml`) |
| `SSRF_GUARD` | `true` | Reject feed URLs and RSS redirect targets that are non-http(s) or resolve to non-public addresses |
| `FETCH_PROXY` | *(empty)* | Proxy for source traffic only (`http://` or `socks5://` URL of a local proxy client). Empty = direct; LLM/embedding endpoints are never proxied |
| `RSS_MAX_REDIRECTS` | `5` | Maximum redirect hops for one RSS fetch; each hop is revalidated by `SSRF_GUARD` |
| `RSS_HOST_MIN_INTERVAL` | `1.0` | Minimum seconds between requests to the same host, shared by all RSS feeds and their redirect hops (`0` disables spacing) |
| `EVENT_LINK_DAYS` | `14` | How far back new clusters may link to stored events by article-ID overlap |
| `VECTOR_INDEX_ENABLED` | `true` | Mirror event vectors into a sqlite-vec KNN index when the extension loads; set `false` to force the JSON cosine scan (the JSON table is always written and remains authoritative) |
| `REANALYZE_KNOWN_ARTICLES` | `false` | When `false`, articles already in the database reuse their stored analysis instead of triggering new model calls |
| `REQUIRE_APPROVAL` | `false` | Pause every run before the analysis node and wait for a human decision (dashboard「运维」, `airadar resume --approve/--reject`, or `POST /api/v1/runs/{id}/approval`). Off by default so the timer runs unattended |
| `BRIEF_WINDOW_HOURS` | `24` | Events considered by the daily brief |
| `BRIEF_MAX_EVENTS` | `15` | Maximum events listed in the daily brief (trusted tiers only) |
| `BRIEF_MAX_LEADS` | `10` | Maximum unverified leads listed at the end of the brief (`0` hides the section; they are still counted in the header) |
| `BRIEF_TIMEZONE` | `UTC` | Timezone used for the brief's date label (for example `Asia/Shanghai`) |
| `SCHEDULE_INTERVAL_MINUTES` | `360` | Interval between runs in `airadar schedule` (minimum 15) |
| `DATA_FRESHNESS_HOURS` | `8` | Freshness watchdog: the dashboard turns red once the newest **finished** run is older than this. Keep it above the schedule cadence, or a normal gap reads as an outage |
| `EVAL_REPORT_PATH` | `eval/report.md.json` | Report read by the dashboard's 评测 tab (`GET /api/v1/evaluation`); relative paths prefer the working directory, then the project root |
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

- Have a human confirm the labels in `eval/labels.yaml` (still marked `待人工复核`). The set itself has since grown to 117 articles / 14 event groups, and cross-run continuity (stored events + event vectors) is now measured in the same pairwise frame as section 4 of the report — only the human review is outstanding.
- The SSE stream polls one database fingerprint per interval; a write-heavy deployment would want per-table fingerprints or event-driven notification instead of the single aggregate. The dashboard also keeps all loaded events in memory when 加载更多 appends pages — fine for tens of thousands of events, worth revisiting beyond that.

## License

MIT. If you port code from other MIT-licensed projects, retain their original copyright and license notices.

Vendored third-party file (needed because the dashboard must work offline):

| File | Project | License |
|---|---|---|
| `web/vendor/vue.global.prod.js` | Vue 3.5.13 (runtime + template compiler, production build) | MIT — full text in `web/vendor/LICENSE-vue.txt` |
| `app/data/public_suffix_list.dat` | Public Suffix List snapshot, VERSION `2026-11-11_13-52-29_UTC`, COMMIT `7786aac` | MPL 2.0 — header in the file; source https://publicsuffix.org/list/public_suffix_list.dat |

The PSL snapshot is data, not code. Refresh it with:

```bash
curl -fsSL https://publicsuffix.org/list/public_suffix_list.dat -o app/data/public_suffix_list.dat
.venv/bin/python -m pytest -q tests/test_domains.py
```
