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
const EVENT_PAGE = 30;
// Build stamp, cross-checked against data-build in index.html (a pytest keeps
// them in sync). If the browser mixes an old app.js with a new page — the
// heuristic-cache bug that once blanked the dashboard — the mismatch is shown
// instead of rendering half-blind.
const BUILD = "2026-11-22.3";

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

// Apply the saved theme before Vue mounts to avoid a color flash.
const THEME_KEY = "radar_theme";
const THEMES = ["dark", "auto", "light"];
const THEME_LABELS = { dark: "深色", auto: "跟随系统", light: "浅色" };
function readTheme() {
  try {
    const saved = session.storage?.getItem(THEME_KEY);
    return THEMES.includes(saved) ? saved : "light";
  } catch {
    return "light";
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

async function writeJson(method, path, body) {
  const init = { method, headers: { accept: "application/json", ...authHeaders() } };
  if (body !== undefined) {
    init.headers["content-type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  if (response.status === 204) return null;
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

const postJson = (path, body) => writeJson("POST", path, body);

const { createApp, ref, computed, nextTick, onMounted, watch } = Vue;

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
    const topicOptions = ref([]);
    const topicId = ref("");
    const topicReport = ref(null);
    const topicBusy = ref(false);
    const topicError = ref("");
    const topicEditor = ref(null);
    const topicSaving = ref(false);
    const topicSaveError = ref("");
    const topicSelection = computed(() => topicOptions.value.find((item) => item.id === topicId.value));
    let topicEpoch = 0;
    const topicSources = { local: "雷达资料库", github: "GitHub 正式发布", hn: "Hacker News" };
    const topicStatuses = { ok: "已查询", empty: "无匹配", partial: "覆盖有限", error: "查询失败" };
    const topicSections = [
      { key: "verified", title: "已核实更新", sort: "按原始发布时间", empty: "这个窗口内没有找到可核实的更新。" },
      { key: "discussion", title: "社区讨论与线索", sort: "按讨论热度和发帖时间", empty: "这个窗口内没有找到匹配的讨论。" },
    ];

    async function loadTopic(id = topicId.value, refreshOptions = false, force = false) {
      const epoch = ++topicEpoch;
      topicId.value = id;
      topicReport.value = null;
      topicBusy.value = true;
      topicError.value = "";
      try {
        if (refreshOptions || !topicOptions.value.length) {
          const options = await getJson(`${api}/topics`);
          if (epoch !== topicEpoch) return;
          topicOptions.value = options.items;
        }
        if (!topicOptions.value.some((item) => item.id === topicId.value)) {
          topicId.value = topicOptions.value[0]?.id || "";
        }
        if (!topicId.value) return;
        const path = `${api}/topics/${encodeURIComponent(topicId.value)}`;
        const result = force ? await postJson(`${path}/refresh`) : await getJson(path);
        if (epoch === topicEpoch) topicReport.value = result;
      } catch (err) {
        if (epoch !== topicEpoch) return;
        if (err instanceof UnauthorizedError) needToken.value = true;
        topicError.value = err instanceof UnauthorizedError ? "保存有效令牌后可查看专题。" : "专题暂时无法加载，请重试。";
      } finally {
        if (epoch === topicEpoch) topicBusy.value = false;
      }
    }

    async function reloadTopicSnapshot() {
      if (tab.value !== "topics" || topicBusy.value || topicSaving.value || topicSelection.value?.preset !== false) return;
      const epoch = topicEpoch;
      try {
        const result = await getJson(`${api}/topics/${encodeURIComponent(topicId.value)}`);
        if (epoch === topicEpoch && (!topicReport.value || result.attempted_at >= topicReport.value.attempted_at)) {
          topicReport.value = result;
        }
      } catch {
        // Keep the visible snapshot during transient stream or network issues.
      }
    }

    async function editTopic(option) {
      topicSaveError.value = "";
      topicEditor.value = option
        ? { id: option.id, name: option.name, repo: option.repo, keywords: option.keywords.join("\n") }
        : { id: "", name: "", repo: "", keywords: "" };
      await nextTick();
      document.getElementById("topic-name")?.focus();
    }

    async function saveTopic() {
      const { id, name, repo, keywords } = topicEditor.value;
      const terms = keywords.split(/[\n,，、]+/).map((value) => value.trim()).filter(Boolean);
      topicSaveError.value = "";
      if (!name.trim() || !repo.trim() || terms.length < 1 || terms.length > 4 || terms.some((value) => value.length > 80)) {
        topicSaveError.value = "请填写名称、GitHub 仓库及 1–4 个关键词，每个关键词最多 80 字。";
        return;
      }
      topicSaving.value = true;
      try {
        const collection = `${api}/topics`;
        const saved = await writeJson(id ? "PUT" : "POST", id ? `${collection}/${id}` : collection, {
          name: name.trim(), repo: repo.trim(), keywords: terms,
        });
        topicEditor.value = null;
        await loadTopic(saved.id, true);
      } catch (err) {
        if (err instanceof UnauthorizedError) needToken.value = true;
        topicSaveError.value = "保存失败。请检查操作权限和仓库格式（owner/repo 或 GitHub 仓库首页链接）。";
      } finally {
        topicSaving.value = false;
      }
    }

    async function removeTopic(option) {
      if (!window.confirm(`删除「${option.name}」？`)) return;
      topicSaveError.value = "";
      topicSaving.value = true;
      try {
        await writeJson("DELETE", `${api}/topics/${encodeURIComponent(option.id)}`);
        topicEditor.value = null;
        await loadTopic("", true);
      } catch (err) {
        if (err instanceof UnauthorizedError) needToken.value = true;
        topicSaveError.value = "删除失败。请刷新专题列表后重试。";
      } finally {
        topicSaving.value = false;
      }
    }

    const events = ref([]);
    const breakouts = ref({ items: [] });
    const breakoutReasons = {
      official_executive_change: "核心高管变动",
      high_impact: "高影响变动",
      high_engagement_hn: "社区热议",
    };
    const breakoutStatuses = { official: "官方确认", reported: "权威媒体报道", unverified: "待核实" };
    const breakoutSourceLabels = { official: "官方原文", reporting: "独立报道", community: "社区讨论" };
    const aihot = ref(null);
    const aihotId = ref("");
    const headlineUrls = ref({});
    const reader = ref("trusted");
    const isSelection = computed(() => reader.value === "aihot");
    const eventsTotal = ref(0);  // filtered total (server-side q/category/sort aware)
    const categoryFacets = ref([]);  // server-side chip counts (q-aware, category-agnostic)
    const tierFacets = ref([]);  // server-side provenance counts (q/category-aware, tier-agnostic)
    const loadingMore = ref(false);
    const live = ref(false);     // SSE stream currently open
    const selectedId = ref("");
    const selectedEvent = computed(() => events.value.find((event) => event.id === selectedId.value));
    const eventArticles = ref([]);
    const detailLoading = ref(false);
    const detailError = ref("");
    const eventListError = ref(false);
    const mobileDetail = ref(false);
    let detailEpoch = 0;
    let selectedButton = null;
    const statusTab = computed(() => ["ops", "llm", "eval"].includes(tab.value));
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
    const tier = ref("trusted");
    const period = ref(24);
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
    const localDate = new Intl.DateTimeFormat("zh-CN", { month: "long", day: "numeric", weekday: "long" }).format(new Date());
    const timeFormatter = new Intl.DateTimeFormat("zh-CN", { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
    const dateTimeFormatter = new Intl.DateTimeFormat("zh-CN", {
      month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    });
    function localTime(value, includeDate = false) {
      if (!value) return "—";
      const timestamp = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(value) ? value.replace(" ", "T") + "Z" : value;
      const date = new Date(timestamp);
      return Number.isNaN(date.getTime()) ? "—" : (includeDate ? dateTimeFormatter : timeFormatter).format(date);
    }

    const partialCoverage = computed(() => {
      const coverage = freshness.value?.coverage;
      return Boolean(coverage && coverage.succeeded > 0 && coverage.succeeded < coverage.configured);
    });
    const coverageLabel = computed(() => {
      const state = freshness.value?.state;
      if (state === "no_coverage") return "采集覆盖中断";
      if (state === "never_ran") return "等待首次采集";
      if (state === "stale") return "数据可能已过期";
      if (partialCoverage.value) return "部分信源未成功";
      return freshness.value?.coverage ? "采集正常" : "信源覆盖未记录";
    });

    /** One place builds event queries so filters/sort always travel together.
     *  Searching is server-side: filtering only the loaded page silently hides
     *  matches sitting in not-yet-loaded pages. */
    function eventQuery(limit, offset = 0) {
      const params = new URLSearchParams({ limit: String(limit), offset: String(offset), sort: sortBy.value });
      if (!isSelection.value && category.value) params.set("category", category.value);
      if (tier.value) params.set("tier", tier.value);
      if (period.value) params.set("hours", String(period.value));
      if (!isSelection.value && q.value.trim()) params.set("q", q.value.trim());
      return `${api}/events?${params}`;
    }

    function applyEventPage(page) {
      events.value = page.items || [];
      headlineUrls.value = page.headline_urls || {};
      eventsTotal.value = page.total ?? events.value.length;
      if (Array.isArray(page.categories)) categoryFacets.value = page.categories;
      if (Array.isArray(page.tiers)) tierFacets.value = page.tiers;
      if (!events.value.some((event) => event.id === selectedId.value)) {
        if (!isSelection.value) mobileDetail.value = false;
        selectedId.value = events.value[0]?.id || "";
      }
    }

    async function loadEventDetail(id) {
      const epoch = ++detailEpoch;
      detailError.value = "";
      detailLoading.value = Boolean(id);
      eventArticles.value = [];
      if (!id) return;
      try {
        const { event, articles } = await getJson(api + "/events/" + encodeURIComponent(id));
        if (epoch !== detailEpoch) return;
        eventArticles.value = (articles || []).sort((left, right) =>
          Number(right.id === event.headline_article_id) - Number(left.id === event.headline_article_id));
      } catch (error) {
        if (epoch === detailEpoch) detailError.value = "证据加载失败：" + error.message;
      } finally {
        if (epoch === detailEpoch) detailLoading.value = false;
      }
    }

    async function selectEvent(id, event) {
      if (isSelection.value) aihotId.value = id;
      else selectedId.value = id;
      if (!globalThis.matchMedia?.("(max-width: 900px)").matches) return;
      selectedButton = event.currentTarget;
      mobileDetail.value = true;
      await nextTick();
      document.getElementById("radar-detail-title")?.focus();
    }

    async function closeDetail() {
      mobileDetail.value = false;
      await nextTick();
      selectedButton?.focus();
    }

    function switchReader(mode) {
      if (reader.value === mode) return;
      q.value = "";
      category.value = "";
      reader.value = mode;
      if (mode !== "aihot") tier.value = mode;
      mobileDetail.value = false;
    }

    function linkKey(value) {
      try {
        const url = new URL(value);
        if (!["https:", "http:"].includes(url.protocol)) return "";
        for (const key of [...url.searchParams.keys()]) {
          if (key.toLowerCase().startsWith("utm_") || ["ref", "source", "gclid", "fbclid"].includes(key.toLowerCase())) {
            url.searchParams.delete(key);
          }
        }
        url.searchParams.sort();
        return url.host.toLowerCase() + url.pathname.replace(/\/$/, "") + url.search;
      } catch {
        return "";
      }
    }

    const selectionItems = computed(() => aihot.value?.items || []);
    const topics = computed(() => isSelection.value
      ? [...new Set(selectionItems.value.map((item) => item.category).filter(Boolean))]
          .map((name) => ({ name, count: selectionItems.value.filter((item) => item.category === name).length }))
      : categoryFacets.value);
    const selectedItems = computed(() => {
      const search = q.value.trim().toLowerCase();
      return selectionItems.value.filter((item) => (!category.value || item.category === category.value) &&
        [item.title, item.originalTitle, item.summary, item.source?.name].some((value) =>
          typeof value === "string" && value.toLowerCase().includes(search)));
    });
    const aihotByOriginal = computed(() => {
      const matches = new Map();
      for (const item of selectionItems.value) {
        const key = linkKey(item.links?.original);
        if (key && !matches.has(key) && /[\u3400-\u9fff]/.test(item.title)) matches.set(key, item);
      }
      return matches;
    });
    const headlineMatch = (event) => aihotByOriginal.value.get(linkKey(headlineUrls.value[event?.id]));
    const headline = (event) => /[\u3400-\u9fff]/.test(event.title) ? event.title : headlineMatch(event)?.title || event.title;
    const pickedAi = computed(() => selectedItems.value.find((item) => item.id === aihotId.value));
    const readerTitle = computed(() => ({ aihot: "中文精选", trusted: "可信事件", unverified: "待核实线索" })[reader.value]);

    watch(selectedItems, (items) => {
      if (items.some((item) => item.id === aihotId.value)) return;
      aihotId.value = items[0]?.id || "";
      if (isSelection.value) mobileDetail.value = false;
    });

    // The first page must be re-fetched when search/category/sort change. The
    // API hard-caps limit at 500 (routes.py ge/le); loading more than that
    // would 422 the next SSE refresh, so the window stops at the cap and
    // 加载更多 stops offering pages past it.
    const EVENT_WINDOW_MAX = 500;
    let eventEpoch = 0;  // stale-response guard: only the newest query may write
    async function fetchEvents(query) {
      const epoch = ++eventEpoch;
      try {
        const page = await getJson(query);
        if (epoch === eventEpoch) applyEventPage(page);
      } catch (error) {
        if (epoch === eventEpoch) {
          eventListError.value = true;
          applyEventPage({});
          needToken.value ||= error instanceof UnauthorizedError;
        }
      }
    }

    async function loadAll() {
      busy.value = true;
      loadError.value = "";
      eventListError.value = false;
      try {
        const keepWindow = Math.min(EVENT_WINDOW_MAX, Math.max(EVENT_PAGE, events.value.length));
        const epoch = ++eventEpoch;
        const [eventPage, runPage, unfinishedPage, sourcePage, briefIndex, healthPage, selection, breakoutsPage] = await Promise.all([
          // Reload keeps the expanded window (加载更多), so an SSE refresh does not
          // collapse the timeline the operator was already reading.
          getJson(eventQuery(keepWindow)),
          getJson(`${api}/runs?limit=20`),
          getJson(`${api}/runs/unfinished`),
          getJson(`${api}/sources/health`),
          getJson(`${api}/briefs?limit=30`),
          // Public endpoint, and the only place the freshness verdict lives: the
          // server owns the threshold, the dashboard only renders the answer.
          getJson(`${api}/health`),
          getJson(api + "/aihot/selected").catch(() => ({ enabled: true, items: [], error: "精选加载失败" })),
          getJson(api + "/breakouts").catch(() => ({ items: [] })),
        ]);
        if (epoch === eventEpoch) {
          filtering.value = false;
          const previousId = selectedId.value;
          applyEventPage(eventPage);
          if (previousId && previousId === selectedId.value && tab.value === "events") loadEventDetail(previousId);
        }
        aihot.value = selection;
        breakouts.value = breakoutsPage;
        if (!selection.enabled && isSelection.value) switchReader("trusted");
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
        headlineUrls.value = { ...headlineUrls.value, ...page.headline_urls };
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

    const filtering = ref(false);
    let filterTimer = null;
    async function loadEvents() {
      clearTimeout(filterTimer);
      filtering.value = true;
      eventListError.value = false;
      const request = eventEpoch + 1;
      await fetchEvents(eventQuery(EVENT_PAGE));
      if (request === eventEpoch) filtering.value = false;
    }

    function clearFilters() {
      q.value = "";
      category.value = "";
    }

    // SSE: the server pushes an `update` frame when the data fingerprint moves,
    // including changes made by runs in other processes. A first frame only
    // primes the baseline (we just loaded everything); later frames reload.
    // Generation counting instead of AbortController: it also works when the
    // dashboard code runs in a jsdom realm, and body.cancel() closes cleanly.
    let streamRun = 0;
    let reloadTimer = null;
    function scheduleReload() {
      if (reloadTimer) return;
      reloadTimer = setTimeout(() => {
        reloadTimer = null;
        if (!busy.value) loadAll();
        reloadTopicSnapshot();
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
              else reloadTopicSnapshot();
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
      topicEpoch++;
      topicOptions.value = [];
      topicReport.value = null;
      topicError.value = "";
      topicBusy.value = false;
      topicEditor.value = null;
      topicSaveError.value = "";
      authMessage.value = session.token ? "令牌已保存（只存在这台浏览器里）" : "已清除令牌";
      needToken.value = false;
      loadError.value = "";
      await loadWhoAmI();
      await loadAll();
      if (tab.value === "topics") await loadTopic();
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

    const categoryLabels = {
      "ai-models": "模型", "ai-products": "产品", industry: "行业", paper: "研究", tip: "教程", opinion: "观点",
      research: "研究论文", model_release: "模型发布", product_update: "产品更新",
      developer_tool: "开发者工具", developer_tools: "开发者工具", models_and_tools: "模型与工具",
      business: "商业动态", community: "社区讨论", general: "综合", other: "其他",
    };
    const categoryLabel = (value) => categoryLabels[value] || value || "未分类";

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

    // Defense in depth for evidence links: the pipeline's URL normalizer
    // (graph/nodes.py) already refuses non-http(s) schemes at write time, but a
    // hand-edited or older database must not turn the dashboard into a
    // javascript:/data: click target either. Unsafe targets render as text.
    const safeHref = (url) => {
      const s = String(url || "");
      return /^https?:\/\//i.test(s) ? s : "";
    };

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
    watch(q, () => {
      if (isSelection.value) return;
      // Invalidate in-flight list requests as soon as the search changes.
      eventEpoch++;
      filtering.value = true;
      clearTimeout(filterTimer);
      filterTimer = setTimeout(loadEvents, 250);
    });
    watch([category, tier, sortBy, period, reader], () => {
      if (!isSelection.value) loadEvents();
      else {
        clearTimeout(filterTimer);
        filtering.value = false;
      }
    });
    watch(selectedId, loadEventDetail);
    watch(tab, (value) => {
      mobileDetail.value = false;
      if (value === "topics" && !topicReport.value && !topicBusy.value) loadTopic();
      else if (value === "topics") reloadTopicSnapshot();
    });
    onMounted(async () => {
      await probeAuth();
      await loadWhoAmI();
      await loadAll();
      startStream();
    });

    return {
      vueVersion: Vue.version,
      tab, statusTab, busy, action, actionMessage, loadError, localDate, localTime,
      authRequired, needToken, tokenInput, authMessage, saveToken, me, canWrite,
      topicOptions, topicId, topicReport, topicBusy, topicError, topicSources, topicStatuses, topicSections, loadTopic,
      topicSelection, topicEditor, topicSaving, topicSaveError, editTopic, saveTopic, removeTopic,
      events, eventsTotal, topics, loadingMore, live, loadMoreEvents, loadEvents, clearFilters, filtering, eventListError,
      aihot, aihotId, isSelection, reader, readerTitle, selectionItems, selectedItems, pickedAi, switchReader, headline, headlineMatch,
      breakouts, breakoutReasons, breakoutStatuses, breakoutSourceLabels,
      eventWindowMax: EVENT_WINDOW_MAX,
      runs, unfinished, sourceHealth, healthSummary, freshness, partialCoverage, coverageLabel, briefs, brief,
      evaluation, evaluationError,
      q, category, categoryLabel, tier, sortBy, period, selectedBrief, selectedRun,
      selectedId, selectedEvent, eventArticles, detailLoading, detailError, mobileDetail, selectEvent, closeDetail, loadEventDetail,
      theme, themeLabel, themeIcon, cycleTheme,
      safeHref, tierLabel, tierClass, tierCount, verifiedCount, tierOrder: TIER_ORDER,
      loadAll, runOnce, resume, resetSource, loadBrief, decide,
      runsWithLlm, totals, pct,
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
