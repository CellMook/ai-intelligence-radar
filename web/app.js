/**
 * Dashboard for the AI intelligence radar.
 *
 * No build step and no network dependencies: Vue is vendored under web/vendor
 * (MIT, see LICENSE-vue.txt) and everything else here is plain ES module code.
 * All values are rendered through Vue's escaping or through renderBriefHtml(),
 * which escapes before applying a small markdown subset.
 */

import { renderBriefHtml } from "./markdown.js";

const api = "/api/v1";
const TOKEN_KEY = "radar_token";
const EVENT_PAGE = 200;  // events per fetch; the timeline grows it with 加载更多
const ARTICLE_CAP = 500;  // matches the /articles API cap; at the cap we say so
// Build stamp, cross-checked against data-build in index.html (a pytest keeps
// them in sync). If the browser mixes an old app.js with a new page — the
// heuristic-cache bug that once blanked the dashboard — the mismatch is shown
// instead of rendering half-blind.
const BUILD = "2026-11-18.2";

/** Thrown when the API asks for a token; the dashboard reacts with a token input. */
class UnauthorizedError extends Error {}

// The token lives in localStorage so a reload does not ask again. It is a shared local
// secret, not a per-user credential: whoever can open this browser profile has it.
const session = { token: "", storage: null };
try {
  session.storage = globalThis.localStorage ?? null;
  session.token = session.storage?.getItem(TOKEN_KEY) || "";
} catch {
  session.token = ""; // storage blocked (private mode): keep the token in memory only
}

// Display theme: dark is the factory look for this console; auto follows the OS,
// light is explicit. Persisted beside the token and applied before Vue mounts so
// a light-theme reload does not flash dark.
const THEME_KEY = "radar_theme";
const THEMES = ["dark", "auto", "light"];
const THEME_LABELS = { dark: "深色", auto: "跟随系统", light: "浅色" };
function readTheme() {
  try {
    const saved = session.storage?.getItem(THEME_KEY);
    return THEMES.includes(saved) ? saved : "dark";
  } catch {
    return "dark";
  }
}
function applyTheme(choice) {
  globalThis.document?.documentElement?.setAttribute("data-theme", choice);
}
applyTheme(readTheme());

function authHeaders() {
  return session.token ? { authorization: `Bearer ${session.token}` } : {};
}

function rememberToken(value) {
  session.token = String(value || "").trim();
  try {
    if (session.token) session.storage?.setItem(TOKEN_KEY, session.token);
    else session.storage?.removeItem(TOKEN_KEY);
  } catch {
    /* in-memory only */
  }
}

async function getJson(path) {
  const response = await fetch(path, { headers: { accept: "application/json", ...authHeaders() } });
  if (response.status === 401) throw new UnauthorizedError("API 需要访问令牌");
  if (!response.ok) throw new Error(`${path} → HTTP ${response.status}`);
  return response.json();
}

async function postJson(path, body) {
  const init = { method: "POST", headers: { accept: "application/json", ...authHeaders() } };
  if (body !== undefined) {
    init.headers["content-type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  const payload = await response.json().catch(() => ({}));
  if (response.status === 401) throw new UnauthorizedError("API 需要访问令牌");
  if (!response.ok) {
    // A 409 for a paused run carries {message, approval}; surface the message, not [object Object].
    const detail = payload.detail;
    const text = typeof detail === "string" ? detail : detail && detail.message;
    throw new Error(text || `${path} → HTTP ${response.status}`);
  }
  return payload;
}

const { createApp, ref, computed, onMounted, watch } = Vue;

const app = createApp({
  setup() {
    const tab = ref("events");
    const busy = ref(false);
    const action = ref("");
    const actionMessage = ref("");
    const loadError = ref("");
    const authRequired = ref(false);
    const needToken = ref(false);
    const tokenInput = ref("");
    const authMessage = ref("");

    const events = ref([]);
    const eventsTotal = ref(0);  // filtered total (server-side q/category/sort aware)
    const libraryTotal = ref(0);  // unfiltered count, for honest "matches X of Y" copy
    const categoryFacets = ref([]);  // server-side chip counts (q-aware, category-agnostic)
    const tierFacets = ref([]);  // server-side provenance counts (q/category-aware, tier-agnostic)
    const loadingMore = ref(false);
    const live = ref(false);     // SSE stream currently open
    const articles = ref([]);
    const runs = ref([]);
    const unfinished = ref([]);
    const sourceHealth = ref([]);
    const healthSummary = ref({ healthy: 0, degraded: 0, backoff: 0, due: 0, sources: 0 });
    const freshness = ref(null);  // GET /health → how old the newest successful run is
    const briefs = ref([]);
    const brief = ref(null);
    const evaluation = ref(null);
    const evaluationError = ref("");
    const me = ref(null);  // GET /whoami: {name, role}; null until resolved (assume writable)

    const q = ref("");
    const category = ref("");
    const tier = ref("");  // "", trusted, unverified, or an exact evidence tier
    const sortBy = ref("recent");
    const theme = ref(readTheme());
    const themeLabel = computed(() => THEME_LABELS[theme.value]);
    const themeIcon = computed(() => ({ dark: "🌙", auto: "🖥", light: "☀️" })[theme.value]);
    function cycleTheme() {
      theme.value = THEMES[(THEMES.indexOf(theme.value) + 1) % THEMES.length];
      try {
        session.storage?.setItem(THEME_KEY, theme.value);
      } catch {
        /* storage blocked: the choice still applies for this page load */
      }
      applyTheme(theme.value);
    }
    const selectedBrief = ref("");
    const selectedRun = ref("");
    const clock = ref(new Date().toISOString().slice(0, 16).replace("T", " ") + " UTC");

    /** One place builds event queries so filters/sort always travel together.
     *  Searching is server-side: filtering only the loaded page silently hides
     *  matches sitting in not-yet-loaded pages. */
    function eventQuery(limit, offset = 0) {
      const params = new URLSearchParams({ limit: String(limit), offset: String(offset), sort: sortBy.value });
      if (category.value) params.set("category", category.value);
      if (tier.value) params.set("tier", tier.value);
      if (q.value.trim()) params.set("q", q.value.trim());
      return `${api}/events?${params}`;
    }

    function applyEventPage(page) {
      events.value = page.items || [];
      eventsTotal.value = page.total ?? events.value.length;
      libraryTotal.value = page.library_total ?? eventsTotal.value;
      if (Array.isArray(page.categories)) categoryFacets.value = page.categories;
      if (Array.isArray(page.tiers)) tierFacets.value = page.tiers;
    }

    // The first page must be re-fetched when search/category/sort change. The
    // API hard-caps limit at 500 (routes.py ge/le); loading more than that
    // would 422 the next SSE refresh, so the window stops at the cap and
    // 加载更多 stops offering pages past it.
    const EVENT_WINDOW_MAX = 500;
    let eventEpoch = 0;  // stale-response guard: only the newest query may write
    async function fetchEvents(query) {
      const epoch = ++eventEpoch;
      const page = await getJson(query);
      if (epoch !== eventEpoch) return null;  // a newer filter/sort won; discard
      applyEventPage(page);
      return page;
    }

    async function loadAll() {
      busy.value = true;
      loadError.value = "";
      try {
        const keepWindow = Math.min(EVENT_WINDOW_MAX, Math.max(EVENT_PAGE, events.value.length));
        const epoch = ++eventEpoch;
        const [eventPage, articlePage, runPage, unfinishedPage, sourcePage, briefIndex, healthPage] = await Promise.all([
          // Reload keeps the expanded window (加载更多), so an SSE refresh does not
          // collapse the timeline the operator was already reading.
          getJson(eventQuery(keepWindow)),
          getJson(`${api}/articles?limit=${ARTICLE_CAP}`),
          getJson(`${api}/runs?limit=20`),
          getJson(`${api}/runs/unfinished`),
          getJson(`${api}/sources/health`),
          getJson(`${api}/briefs?limit=30`),
          // Public endpoint, and the only place the freshness verdict lives: the
          // server owns the threshold, the dashboard only renders the answer.
          getJson(`${api}/health`),
        ]);
        if (epoch === eventEpoch) applyEventPage(eventPage);
        articles.value = articlePage.items || [];
        runs.value = runPage.items || [];
        unfinished.value = Array.isArray(unfinishedPage) ? unfinishedPage : unfinishedPage.items || [];
        sourceHealth.value = sourcePage.items || [];
        healthSummary.value = sourcePage.summary || healthSummary.value;
        freshness.value = healthPage && healthPage.freshness ? healthPage.freshness : null;
        briefs.value = briefIndex.items || [];
        if (!selectedBrief.value && briefs.value.length) selectedBrief.value = briefs.value[0].brief_date;
        if (!selectedRun.value && runs.value.length) selectedRun.value = runs.value[0].run_id;
        await loadBrief(selectedBrief.value);
        try {
          evaluation.value = await getJson(`${api}/evaluation`);
          evaluationError.value = "";
        } catch (error) {
          // The report is optional build output; do not fail the whole dashboard over it.
          evaluationError.value = error.message;
          evaluation.value = { available: false, report: null };
        }
        clock.value = new Date().toISOString().slice(0, 16).replace("T", " ") + " UTC";
      } catch (error) {
        loadError.value = error.message;
        needToken.value = error instanceof UnauthorizedError;
      } finally {
        busy.value = false;
      }
    }

    /** Extend the loaded timeline by one page (window capped like the API). */
    async function loadMoreEvents() {
      if (loadingMore.value || events.value.length >= EVENT_WINDOW_MAX) return;
      loadingMore.value = true;
      const epoch = eventEpoch;
      const room = EVENT_WINDOW_MAX - events.value.length;  // never overshoot the cap
      try {
        const page = await getJson(eventQuery(Math.min(EVENT_PAGE, room), events.value.length));
        if (epoch !== eventEpoch) return;  // filters changed mid-flight
        const seen = new Set(events.value.map((event) => event.id));
        events.value = [...events.value, ...(page.items || []).filter((event) => !seen.has(event.id))];
        eventsTotal.value = page.total ?? eventsTotal.value;
        if (Array.isArray(page.categories)) categoryFacets.value = page.categories;
        if (Array.isArray(page.tiers)) tierFacets.value = page.tiers;
      } catch (error) {
        loadError.value = error.message;
      } finally {
        loadingMore.value = false;
      }
    }

    /** Re-fetch the first page when search/category/sort change. */
    let filtering = ref(false);
    async function loadEvents() {
      filtering.value = true;
      try {
        await fetchEvents(eventQuery(EVENT_PAGE));
      } catch (error) {
        loadError.value = error.message;
      } finally {
        filtering.value = false;
      }
    }

    let suppressFilterWatch = false;  // clearFilters refetches once, not twice
    function clearFilters() {
      if (!q.value && !category.value && !tier.value) return;
      // Keep the flag up until after the watchers flush (microtasks run before
      // this macrotask), then the single loadEvents() below is the only fetch.
      suppressFilterWatch = true;
      q.value = "";
      category.value = "";
      tier.value = "";
      clearTimeout(filterTimer);
      loadEvents();
      setTimeout(() => { suppressFilterWatch = false; }, 0);
    }

    // SSE: the server pushes an `update` frame when the data fingerprint moves,
    // including changes made by runs in other processes. A first frame only
    // primes the baseline (we just loaded everything); later frames reload.
    // Generation counting instead of AbortController: it also works when the
    // dashboard code runs in a jsdom realm, and body.cancel() closes cleanly.
    let streamRun = 0;
    let reloadTimer = null;
    function scheduleReload() {
      if (reloadTimer || busy.value) return;
      reloadTimer = setTimeout(() => {
        reloadTimer = null;
        if (!busy.value) loadAll();
      }, 300);
    }

    async function startStream() {
      if (typeof TextDecoder === "undefined") return;  // not a browser-like host
      const run = ++streamRun;
      try {
        const response = await fetch(`${api}/stream`, {
          headers: { accept: "text/event-stream", ...authHeaders() },
        });
        if (run !== streamRun) {
          response.body?.cancel().catch(() => {});
          return;
        }
        if (!response.ok || !response.body) return;
        live.value = true;
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let primed = false;
        while (run === streamRun) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true });
          let boundary;
          while ((boundary = buffer.indexOf("\n\n")) >= 0) {
            const frame = buffer.slice(0, boundary);
            buffer = buffer.slice(boundary + 2);
            if (frame.includes("event: update")) {
              if (primed) scheduleReload();
              primed = true;
            }
          }
        }
        reader.cancel().catch(() => {});
      } catch {
        /* server down, refused stream, or page teardown */
      } finally {
        // Reconnect on every exit path. Scheduling only after a clean stream end
        // meant the first failed reconnect (server still restarting) gave up on
        // auto-refresh for the rest of the page's life.
        if (run === streamRun) {
          live.value = false;
          setTimeout(startStream, 5000);
        }
      }
    }

    /** /api/v1/health is public, so it can tell us whether the rest needs a token. */
    async function probeAuth() {
      try {
        const health = await getJson(`${api}/health`);
        authRequired.value = Boolean(health.auth_required);
      } catch {
        /* unreachable server: loadAll() reports the failure */
      }
    }

    /** Which token am I? A viewer token hides the mutating buttons instead of 403ing them. */
    async function loadWhoAmI() {
      try {
        me.value = await getJson(`${api}/whoami`);
      } catch {
        me.value = null;  // older server or no access: loadAll() surfaces real failures
      }
    }

    async function saveToken() {
      rememberToken(tokenInput.value);
      authMessage.value = session.token ? "令牌已保存（只存在这台浏览器里）" : "已清除令牌";
      needToken.value = false;
      loadError.value = "";
      await loadWhoAmI();
      await loadAll();
      startStream();  // reconnect with the new token (startStream replaces any old one)
    }

    async function loadBrief(date) {
      if (!date) { brief.value = null; return; }
      try {
        brief.value = await getJson(`${api}/briefs/${encodeURIComponent(date)}`);
      } catch {
        // Fall back to the newest brief, but never let the fallback itself reject:
        // this runs inside a watcher, and an unhandled rejection is silent rot.
        try {
          brief.value = briefs.value.length && date === briefs.value[0].brief_date
            ? await getJson(`${api}/briefs/latest`)
            : null;
        } catch {
          brief.value = null;
        }
      }
    }

    async function runOnce() {
      action.value = "run";
      actionMessage.value = "";
      try {
        const result = await postJson(`${api}/runs`);
        const stats = result.stats || {};
        if (result.status === "awaiting_approval") {
          const approval = result.approval || {};
          actionMessage.value = `运行 ${result.run_id} 停在审批门：${approval.articles ?? "-"} 篇候选，批准后才调用模型`;
        } else {
          actionMessage.value = `运行 ${result.run_id} 完成：原始 ${stats.raw_articles ?? "-"} 条 · 事件 ${stats.events ?? "-"}`;
        }
        await loadAll();
      } catch (error) {
        actionMessage.value = `运行失败：${error.message}`;
      } finally {
        action.value = "";
      }
    }

    async function decide(runId, approved) {
      const question = approved
        ? `批准运行 ${runId}？将开始调用本地模型分析候选文章。`
        : `拒绝运行 ${runId}？运行会停在分析前，不写入事件与日报。`;
      if (!window.confirm(question)) return;
      action.value = `decide:${runId}`;
      try {
        const result = await postJson(`${api}/runs/${encodeURIComponent(runId)}/approval`, { approved });
        actionMessage.value = result.status === "rejected"
          ? `运行 ${runId} 已拒绝，未进入分析`
          : `运行 ${runId} 已批准并完成：事件 ${result.stats?.events ?? "-"}`;
        await loadAll();
      } catch (error) {
        actionMessage.value = `审批失败：${error.message}`;
      } finally {
        action.value = "";
      }
    }

    async function resume(runId) {
      if (!window.confirm(`恢复运行 ${runId}？将从检查点的下一个节点继续。`)) return;
      action.value = `resume:${runId}`;
      try {
        const result = await postJson(`${api}/runs/${encodeURIComponent(runId)}/resume`);
        actionMessage.value = result.resumed ? `运行 ${runId} 已恢复并完成` : `运行 ${runId} 已完成，无需恢复`;
        await loadAll();
      } catch (error) {
        actionMessage.value = `恢复失败：${error.message}`;
      } finally {
        action.value = "";
      }
    }

    async function resetSource(sourceId) {
      try {
        await postJson(`${api}/sources/reset?source_id=${encodeURIComponent(sourceId)}`);
        actionMessage.value = `已清除 ${sourceId} 的失败计数，下一轮会重试`;
        await loadAll();
      } catch (error) {
        actionMessage.value = `重置失败：${error.message}`;
      }
    }

    // Category chip counts come from the server (facet on /events): counting the
    // loaded page locally collapsed the chip row to the active category and
    // under-counted libraries bigger than one page.

    // The server already filtered and ordered the loaded window (q/category/sort
    // travel in the query). Re-filtering here was redundant, and the old local
    // re-sort used numeric subtraction on importance_score: a null score made
    // the comparator return NaN and silently shuffled the ranking.
    const visibleEvents = computed(() => events.value);

    const eventDay = (event) => String(event.last_seen || "").slice(0, 10) || "未知日期";

    // Feed header reads like a news digest ("11月09日 周一 · 47 条") instead of
    // a bare ISO date: the human calendar is what the operator scans.
    const WEEKDAYS = ["周日", "周一", "周二", "周三", "周四", "周五", "周六"];
    function dayLabel(day) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return day;
      const date = new Date(`${day}T00:00:00Z`);
      if (Number.isNaN(date.getTime())) return day;
      return `${Number(date.getUTCMonth()) + 1}月${String(date.getUTCDate()).padStart(2, "0")}日 ${WEEKDAYS[date.getUTCDay()]}`;
    }

    const TIER_LABELS = {
      primary: "官方一手",
      authoritative: "权威媒体",
      social: "社交转述",
      aggregator: "聚合/农场",
      unknown: "未知出处",
    };
    const tierLabel = (value) => TIER_LABELS[value] || TIER_LABELS.unknown;
    const tierClass = (value) => `tier-${TIER_LABELS[value] ? value : "unknown"}`;
    const TIER_ORDER = Object.keys(TIER_LABELS);  // one tier order for chips, eval matrix, legends
    const isTrusted = (event) =>
      event?.evidence_tier === "primary" || event?.evidence_tier === "authoritative";
    // Only trusted, non-syndicated publishers raise this number in the pipeline.
    const verifiedCount = (event) => Number(event?.verified_source_count) || 0;
    const tierCount = (name) => {
      const rows = tierFacets.value;
      if (name === "trusted") {
        return rows
          .filter((row) => row.name === "primary" || row.name === "authoritative")
          .reduce((sum, row) => sum + row.count, 0);
      }
      if (name === "unverified") {
        return rows
          .filter((row) => row.name !== "primary" && row.name !== "authoritative")
          .reduce((sum, row) => sum + row.count, 0);
      }
      return rows.find((row) => row.name === name)?.count || 0;
    };

    // "当前热点": what many independent publishers are saying at once, weighted by
    // signal. Counts on the *verified* publisher axis: social relays and farm
    // mirrors are leads, not corroboration, and must not lift an event into the
    // hot list. Only official/authoritative events are eligible at all.
    const heat = (event) =>
      (Number(event.importance_score) || 0) * (1 + 0.15 * Math.max(0, verifiedCount(event) - 1));
    const hotEvents = computed(() =>
      [...events.value]
        .filter(isTrusted)
        .map((event) => ({
          event,
          heat: heat(event),
          // The verified-publisher boost kept per row so the "按信号强度 × 可信发布方"
          // claim is verifiable in the tooltip instead of invisible in the number.
          boost: 1 + 0.15 * Math.max(0, verifiedCount(event) - 1),
        }))
        .sort(
          (a, b) =>
            b.heat - a.heat ||
            verifiedCount(b.event) - verifiedCount(a.event) ||
            (Number(b.event.importance_score) || 0) - (Number(a.event.importance_score) || 0) ||
            String(b.event.last_seen).localeCompare(String(a.event.last_seen))
        )
        .slice(0, 5)
    );

    // Everything below the trust gate is still visible as a lead, never as a
    // headline. The list is capped; the count is honest about the whole window.
    const unverifiedEvents = computed(() =>
      [...events.value]
        .filter((event) => !isTrusted(event))
        .map((event) => ({ event, heat: heat(event) }))
        .sort(
          (a, b) =>
            b.heat - a.heat ||
            String(b.event.last_seen).localeCompare(String(a.event.last_seen))
        )
        .slice(0, 8)
    );
    const unverifiedTotal = computed(
      () => events.value.filter((event) => !isTrusted(event)).length
    );

    // Feed rows read like a digest: time and publisher domain carry the scan,
    // so they move to the front of the meta line.
    const evTime = (event) => {
      const iso = String(event.last_seen || "");
      return iso.length >= 16 ? iso.slice(11, 16) : "";
    };
    const shortDomain = (event) => {
      const domains = event.source_domains || [];
      if (!domains.length) return "";
      return domains.length > 1 ? `${domains[0]} +${domains.length - 1}` : domains[0];
    };

    /** Jump from the hot list to the event card; flash it so the eye catches it. */
    function revealEvent(id) {
      const el = globalThis.document?.getElementById(`ev-${id}`);
      if (!el) return;
      try {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
      } catch {
        /* headless DOMs have no scroll */
      }
      el.classList.add("flash");
      setTimeout(() => el.classList.remove("flash"), 1600);
    }

    // Defense in depth for evidence links: the pipeline's URL normalizer
    // (graph/nodes.py) already refuses non-http(s) schemes at write time, but a
    // hand-edited or older database must not turn the dashboard into a
    // javascript:/data: click target either. Unsafe targets render as text.
    const safeHref = (url) => {
      const s = String(url || "");
      return /^https?:\/\//i.test(s) ? s : "";
    };

    const groupedEvents = computed(() => {
      if (sortBy.value !== "recent") {
        // Importance mode is a flat global ranking: grouping by day there scrambles
        // the date headers out of order and pulls far-apart events under one header.
        // The rank is a real sequence, so it earns a number; the date becomes a chip.
        return visibleEvents.value.map((event, index) => ({
          day: eventDay(event), items: [event], flat: true, rank: index + 1,
        }));
      }
      const groups = [];
      const index = new Map();
      for (const event of visibleEvents.value) {
        const day = eventDay(event);
        if (!index.has(day)) {
          const group = { day, items: [], maxImp: 0 };
          index.set(day, group);
          groups.push(group);
        }
        const group = index.get(day);
        group.items.push(event);
        group.maxImp = Math.max(group.maxImp, Number(event.importance_score) || 0);
      }
      return groups;
    });

    /** Signal-strength buckets: the model's score is not a precise measurement,
     *  so the panel reads it as a 5-level meter, never as a hair-thin exact bar.
     *  A zero/absent score lights nothing: an empty meter is honest, one green
     *  segment for "no signal at all" would not be. */
    const impLevel = (score) => {
      const s = Number(score) || 0;
      return s >= 0.8 ? 5 : s >= 0.65 ? 4 : s >= 0.5 ? 3 : s >= 0.3 ? 2 : s > 0 ? 1 : 0;
    };
    const blipClass = (score) => (score >= 0.7 ? "hot" : score >= 0.45 ? "warn" : score > 0 ? "ok" : "");

    const articlesByEvent = computed(() => {
      const map = {};
      for (const article of articles.value) {
        if (!article.event_id) continue;
        (map[article.event_id] ||= []).push(article);
      }
      return map;
    });

    const runsWithLlm = computed(() =>
      runs.value
        .filter((run) => run.stats && run.stats.llm)
        .map((run) => ({ run_id: run.run_id, finished_at: run.finished_at, llm: run.stats.llm, stats: run.stats }))
    );

    const totals = computed(() => {
      const sum = { calls: 0, failures: 0, total_tokens: 0, prompt_tokens: 0, completion_tokens: 0, latency_seconds_total: 0, latency_seconds_max: 0, reused: 0, analyzed_now: 0 };
      for (const run of runsWithLlm.value) {
        sum.calls += run.llm.calls;
        sum.failures += run.llm.failures;
        sum.total_tokens += run.llm.total_tokens;
        sum.prompt_tokens += run.llm.prompt_tokens;
        sum.completion_tokens += run.llm.completion_tokens;
        sum.latency_seconds_total += run.llm.latency_seconds_total;
        sum.latency_seconds_max = Math.max(sum.latency_seconds_max, run.llm.latency_seconds_max);
        sum.reused += run.stats.analysis_reused || 0;
        sum.analyzed_now += run.stats.articles_analyzed_now || 0;
      }
      return sum;
    });

    const maxTokens = computed(() => Math.max(1, ...runsWithLlm.value.map((run) => run.llm.total_tokens)));
    const pct = (value) => Math.round((value / maxTokens.value) * 100);
    const selectedRunDetail = computed(() => runsWithLlm.value.find((run) => run.run_id === selectedRun.value)?.llm || null);
    const briefHtml = computed(() => renderBriefHtml(brief.value?.markdown));

    const evalReport = computed(() => evaluation.value?.report || null);
    const evalStats = computed(() => evalReport.value?.dataset_stats || {});
    const evalConfig = computed(() => evalReport.value?.config || {});
    const evalFilter = computed(() => evalReport.value?.filter || {});
    const filterRows = computed(() => evalFilter.value.rows || []);
    const titleRows = computed(() => evalReport.value?.clustering?.title_rows || []);
    const semanticRows = computed(() => evalReport.value?.clustering?.semantic_rows || []);
    const evalProduction = computed(() => evalReport.value?.clustering?.production || null);
    const evalProdInfo = computed(() => evalProduction.value?.info || {});
    const evalProdMetrics = computed(() => evalProduction.value?.metrics || {});
    const evalCrossRun = computed(() => evalReport.value?.clustering?.cross_run || null);
    const evalCrossInfo = computed(() => evalCrossRun.value?.info || {});
    const evalCrossMetrics = computed(() => evalCrossRun.value?.metrics || {});
    const evalCoverage = computed(() => evalReport.value?.vector_coverage || [0, 0, 0]);
    // Provenance tiering is a deterministic rule set, so its eval numbers read as a
    // rule-vs-annotation agreement check. Same tier order as the timeline's filter row.
    const evalEvidence = computed(() => evalReport.value?.evidence || null);
    const evalEvidenceRows = computed(() => {
      const matrix = evalEvidence.value?.confusion || {};
      return TIER_ORDER.filter((name) => matrix[name]).map((expected) => ({
        expected,
        cells: TIER_ORDER.map((predicted) => (matrix[expected] || {})[predicted] || 0),
      }));
    });
    const fmt = (value, digits = 3) => (typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "-");
    const isProdThreshold = (value, production) =>
      typeof value === "number" && typeof production === "number" && Math.abs(value - production) < 1e-9;

    const backoffSources = computed(() => sourceHealth.value.filter((row) => row.status === "backoff"));
    const canWrite = computed(() => !me.value || me.value.role !== "viewer");
    const pausedRuns = computed(() => unfinished.value.filter((row) => row.status === "awaiting_approval"));
    const crashedRuns = computed(() => unfinished.value.filter((row) => row.status !== "awaiting_approval"));
    const statusClass = (status) => ({ healthy: "ok", degraded: "warn", backoff: "warn", due: "dim" })[status] || "dim";

    /** One line describing what a paused or crashed run is waiting for. */
    function runNote(run) {
      const approval = run.stats && run.stats.approval;
      if (run.status === "awaiting_approval" && approval) {
        const parts = [`${approval.articles ?? 0} 篇候选`];
        if (approval.source_count) parts.push(`${approval.source_count} 个信源`);
        if (approval.top_titles && approval.top_titles.length) parts.push(approval.top_titles[0]);
        return parts.join(" · ");
      }
      return "进程中断，从最后一个完成的节点继续";
    }

    watch(selectedBrief, (date) => loadBrief(date));
    // Typing re-queries the server, but debounced: one keystroke should not be a request.
    // The q watcher only schedules; category/sort switch immediately.
    let filterTimer = null;
    watch(q, () => {
      clearTimeout(filterTimer);
      if (suppressFilterWatch) return;
      filterTimer = setTimeout(loadEvents, 250);
    });
    watch(category, () => {
      if (!suppressFilterWatch) loadEvents();
    });
    watch(tier, () => {
      if (!suppressFilterWatch) loadEvents();
    });
    watch(sortBy, () => {
      if (!suppressFilterWatch) loadEvents();
    });
    onMounted(async () => {
      await probeAuth();
      await loadWhoAmI();
      await loadAll();
      startStream();
    });

    return {
      vueVersion: Vue.version,
      tab, busy, action, actionMessage, loadError, clock,
      authRequired, needToken, tokenInput, authMessage, saveToken, me, canWrite,
      events, eventsTotal, libraryTotal, categoryFacets, tierFacets, loadingMore, live, loadMoreEvents, clearFilters, filtering,
      eventWindowMax: EVENT_WINDOW_MAX,
      articles, articleCap: ARTICLE_CAP, runs, unfinished, sourceHealth, healthSummary, freshness, briefs, brief,
      evaluation, evaluationError,
      q, category, tier, sortBy, selectedBrief, selectedRun,
      theme, themeLabel, themeIcon, cycleTheme,
      dayLabel, heat, hotEvents, unverifiedEvents, unverifiedTotal, evTime, shortDomain, revealEvent, safeHref,
      tierLabel, tierClass, tierCount, isTrusted, verifiedCount, tierOrder: TIER_ORDER,
      loadAll, runOnce, resume, resetSource, loadBrief, decide,
      visibleEvents, groupedEvents, articlesByEvent, runsWithLlm, totals, pct,
      impLevel, blipClass,
      selectedRunDetail, briefHtml, backoffSources, statusClass, pausedRuns, crashedRuns, runNote,
      evalStats, evalConfig, evalFilter, filterRows, titleRows, semanticRows,
      evalProduction, evalProdInfo, evalProdMetrics,
      evalCrossRun, evalCrossInfo, evalCrossMetrics,
      evalCoverage, evalEvidence, evalEvidenceRows, fmt, isProdThreshold,
    };
  },
});

// Vue's production build swallows render errors (console only) and leaves the
// DOM half-patched — that is how a broken update looks like a blank page.
// Route every caught error through the boot banner instead.
app.config.errorHandler = (err, _instance, info) => {
  console.error("dashboard render error:", info, err);
  globalThis.__radarBootError?.(`渲染（${info}）`, (err && err.message) || String(err));
};
app.mount("#app");

// Stale-cache tripwire: the served page carries its build stamp; a script from
// a different deploy would otherwise half-render silently (new template, old
// helpers → missing widgets or a crash). Say it out loud instead.
const buildStamp = globalThis.document?.querySelector("#app")?.getAttribute("data-build");
if (buildStamp && buildStamp !== BUILD) {
  globalThis.__radarBootError?.("版本", `页面是 ${buildStamp}，脚本是 ${BUILD}，浏览器混用了新旧版本`);
}
