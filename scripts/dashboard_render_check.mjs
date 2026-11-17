/**
 * Real render check for the dashboard: mounts the in-DOM Vue template in jsdom
 * against a running API and asserts the views actually produce content.
 *
 * Dev-only. Needs a server (airadar serve) and `npm i jsdom` — it is not part of
 * the pytest suite and adds no Python dependency.
 *
 *   node scripts/dashboard_render_check.mjs [http://127.0.0.1:8000] [web目录]
 *
 * Read-only: it only issues GET requests, so it is safe to run against the live
 * database. It does not click the mutating buttons (run / resume / reset), which
 * are covered by the pytest suite instead.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

let JSDOM;
try {
  ({ JSDOM } = await import("jsdom"));
} catch {
  console.error("需要 jsdom（仅开发检查，不是项目依赖）：npm i jsdom");
  process.exit(2);
}

const base = process.argv[2] || "http://127.0.0.1:8000";
const web = process.argv[3] || join(dirname(fileURLToPath(import.meta.url)), "..", "web");
// Set DASHBOARD_TOKEN when the server has API_TOKEN configured: it is put into the
// jsdom localStorage before app.js runs, which is exactly how the real page gets a token.
const token = process.env.DASHBOARD_TOKEN || "";
// Set DASHBOARD_EXPECT_ROLE=viewer to verify the role-gated dashboard for a viewer token.
const expectRole = process.env.DASHBOARD_EXPECT_ROLE || "";

const failures = [];
const ok = (label, condition, detail = "") => {
  if (condition) console.log(`  ok   ${label}${detail ? ` — ${detail}` : ""}`);
  else {
    failures.push(label);
    console.log(`  FAIL ${label}${detail ? ` — ${detail}` : ""}`);
  }
};

const html = readFileSync(join(web, "index.html"), "utf8").replace(/<script[\s\S]*?<\/script>/g, "");
// app.js is an ES module in the browser; jsdom cannot load modules, so the two
// files are inlined as classic scripts instead.
const markdown = readFileSync(join(web, "markdown.js"), "utf8").replace(/^export /gm, "");
const app = readFileSync(join(web, "app.js"), "utf8").replace(/^import .*$/gm, "");
const vue = readFileSync(join(web, "vendor", "vue.global.prod.js"), "utf8");

const dom = new JSDOM(html, { url: base, runScripts: "dangerously", pretendToBeVisual: true });
const { window } = dom;
window.fetch = (path, init) => fetch(new URL(path, base), init);
window.confirm = () => true;
if (token) window.localStorage.setItem("radar_token", token);
window.eval(vue);
window.eval(markdown);
window.eval(app);

const settle = async (ms = 400) => {
  for (let i = 0; i < 12; i++) {
    await new Promise((resolve) => setTimeout(resolve, ms / 4));
    if (!window.document.querySelector(".spinner")) break;
  }
  await new Promise((resolve) => setTimeout(resolve, 150));
};
const $$ = (selector) => [...window.document.querySelectorAll(selector)];
const text = (selector) => window.document.querySelector(selector)?.textContent?.trim() || "";
const clickTab = async (label) => {
  const button = $$("nav.tabs button").find((b) => b.textContent.trim() === label);
  button.click();
  await settle(150);
};

await settle();

console.log(`\nrender check against ${base}`);
ok("mounted without errors", !window.JSDOM_ERROR, text(".banner.error"));
ok("alert strip consistent with unfinished runs", $$(".alerts .alert").length <= 3);
{
  const appSrc = await (await fetch(`${base}/app.js`)).text();
  const build = appSrc.match(/const BUILD = "([^"]+)"/);
  const stamp = window.document.querySelector("#app")?.getAttribute("data-build");
  ok("served page and script share one build stamp", !!build && stamp === build[1], `${stamp} vs ${build?.[1]}`);
}
ok("events rendered", $$(".event").length > 0, `${$$(".event").length} 个事件卡`);
ok("timeline grouped by day", $$(".daygroup").length > 0, `${$$(".daygroup").length} 天`);
ok("event chips show independent publishers", text(".event .chips").includes("独立发布方"));

// Importance mode must render as a flat ranking: no day headers, dates on cards.
{
  const clickSeg = (label) =>
    $$(".sortseg button")
      .find((button) => button.textContent.trim() === label)
      .click();
  clickSeg("按重要性");
  await settle(300);
  ok("importance mode has no day headers", $$(".daygroup h2.day").length === 0);
  const scores = $$(".event .score b")
    .map((el) => Number(el.textContent))
    .filter(Number.isFinite);
  ok(
    "importance mode renders a descending ranking",
    scores.length > 5 && scores.every((value, i) => i === 0 || value <= scores[i - 1]),
    `${scores.length} 张卡`
  );
  ok("importance cards carry a date chip", /\d{4}-\d{2}-\d{2}/.test(text(".event .chips")));
  clickSeg("按最近出现");
  await settle(300);
  ok("recent mode regroups by day", $$(".daygroup h2.day").length > 0, `${$$(".daygroup h2.day").length} 天`);
  ok(
    "day headers read like a digest (11月09日 周一)",
    /\d{1,2}月\d{2}日 周[一二三四五六日]/.test(text(".daygroup h2.day")),
    text(".daygroup h2.day")
  );
}
ok("hot list shows the strongest current signals", $$(".hotlist li").length === 5, `${$$(".hotlist li").length} 条热点`);
ok(
  "hot list headlines are Chinese (raw titles live on evidence links)",
  $$(".hotlist .hot-name").every((el) => /[\u4e00-\u9fff]/.test(el.textContent)),
  $$(".hotlist .hot-name").map((e) => e.textContent.trim().slice(0, 18)).join(" / ")
);
ok(
  "hot scores are whole-number heat on the 0-100 scale",
  $$(".hotlist .hot-score").every((el) => /^(?:[1-9]\d?|100)热度$/.test(el.textContent.trim())),
  $$(".hotlist .hot-score").map((e) => e.textContent.trim()).join("/")
);
ok(
  "hot rows explain the formula (signal × publisher boost)",
  $$(".hotlist .hot-score").every((el) => (el.getAttribute("title") || "").includes("发布方加成"))
);
{
  const hotLink = window.document.querySelector(".hotlist .hot-name");
  hotLink.click();
  await settle(50);
  ok("hot list jumps to its event card", !!window.document.querySelector(".event.flash"), "闪烁定位生效");
}
ok("evidence chain available", $$("details").length > 0, `${$$("details").length} 个可展开证据链`);

// SSE auto-refresh: the chip appears once the stream from /api/v1/stream connects.
ok(
  "auto-refresh stream connected",
  $$(".topbar .chip.ok").some((chip) => chip.textContent.includes("自动刷新")),
  $$(".topbar .chip.ok").map((chip) => chip.textContent.trim()).join(" / ")
);

// Pagination: the 加载更多 button must appear exactly when the loaded window
// is smaller than the server's total.
let totalEvents = 0;
try {
  totalEvents = (await (await fetch(new URL("/api/v1/health", base))).json()).events ?? 0;
} catch {
  /* health probe optional; the consistency check below still runs */
}
const moreButton = $$("button").find((button) => button.textContent.includes("加载更多"));
if (totalEvents > 200) {
  ok("load-more offered beyond the first page", Boolean(moreButton), moreButton?.textContent.trim());
} else {
  ok("load-more hidden when the timeline fits one page", !moreButton, `库里共 ${totalEvents} 个事件`);
}

const firstBefore = text(".event h3");
const clickChip = (label) =>
  $$(".catrow .fchip").find((chip) => chip.textContent.trim().startsWith(label)).click();
$$(".sortseg button").find((button) => button.textContent.trim() === "按重要性").click();
await settle(300);
ok("sort switch changes order", text(".event h3") !== firstBefore, `${firstBefore.slice(0, 18)} → ${text(".event h3").slice(0, 18)}`);
// Pick a chip that must actually narrow the list: a facet whose count is below the
// number of events currently rendered. (The biggest category can exceed the page
// size — 203 research events vs a 200-row page — and then clicking it changes
// nothing, which is a property of the data, not a bug in the filter.)
const beforeChipCount = $$(".event").length;
const facetCount = (chip) => Number((chip.textContent.trim().match(/(\d+)\s*$/) || [])[1] || 0);
const catChip =
  $$(".catrow .fchip")
    .filter((chip) => !chip.textContent.trim().startsWith("全部分类"))
    .find((chip) => facetCount(chip) > 0 && facetCount(chip) < beforeChipCount) ?? $$(".catrow .fchip")[1];
const catName = catChip.textContent.trim().split(/\s/)[0];
catChip.click();
await settle(300);
ok(
  "category chip narrows the timeline",
  $$(".event").length > 0 && $$(".event").length < beforeChipCount,
  `${$$(".event").length} 个事件（分类 ${catName}，全部 ${beforeChipCount}）`
);
ok("active category chip is marked", $$(".catrow .fchip.on").length === 1);
ok(
  "other category chips stay visible while filtered",
  $$(".catrow .fchip").length > 2,
  `${$$(".catrow .fchip").length} chips（服务端 facet）`
);
ok(
  "filter controls expose aria-pressed state",
  $$(".catrow .fchip, .sortseg button").every((el) => el.getAttribute("aria-pressed") !== null)
);
clickChip("全部分类");
await settle(300);

const search = window.document.querySelector(".toolbar input");
search.value = "zzz-不可能命中";
search.dispatchEvent(new window.Event("input"));
await settle(800);  // 250ms debounce + server round-trip: honest debounced search, no optimistic fake
ok("search filters the timeline", $$(".event").length === 0, text(".empty"));
search.value = "";
search.dispatchEvent(new window.Event("input"));
await settle(200);

// Server-side search: a needle that lives deep in the library must match even
// when it is not in the first client-side pass — the toolbar switches to the
// 匹配 X / 库内 Y form once the filtered query round-trips.
search.value = "vLLM";
search.dispatchEvent(new window.Event("input"));
await settle(900);
ok("search runs against the whole library", /匹配 \d+ \/ 库内 \d+/.test(text(".toolbar .muted")), text(".toolbar .muted"));
search.value = "";
search.dispatchEvent(new window.Event("input"));
await settle(900);

// Theme toggle: dark → system → light, written to <html data-theme> and localStorage.
const themeBtn = window.document.querySelector(".theme-btn");
ok("theme toggle present", Boolean(themeBtn), themeBtn?.textContent.trim());
themeBtn.click();
await settle(50);
const theme1 = window.document.documentElement.getAttribute("data-theme");
themeBtn.click();
await settle(50);
const theme2 = window.document.documentElement.getAttribute("data-theme");
ok(
  "theme cycles dark → system → light and persists",
  theme1 === "auto" && theme2 === "light" && window.localStorage.getItem("radar_theme") === "light",
  `${theme1} → ${theme2}`
);

await clickTab("日报");
ok("brief markdown rendered", !!window.document.querySelector(".brief h2"), text(".brief h2"));
ok("brief body has content", (text(".brief").length || 0) > 200, `${text(".brief").length} 字符`);

await clickTab("LLM 用量");
const llmRows = $$("table.grid tbody tr");
ok("llm usage table populated", llmRows.length > 0, `${llmRows.length} 次运行`);
ok("kpi totals positive", Number(text(".card .v").replace(/[^\d]/g, "")) > 0, `总调用 ${text(".card .v")}`);
if (llmRows.length) {
  llmRows[0].click();
  await settle(150);
  ok("by_purpose breakdown opens", $$("table.grid").length >= 2, `${$$("table.grid").length} 张表`);
}

await clickTab("评测");
const evalKeys = $$(".card .k").map((el) => el.textContent.trim());
ok("evaluation summary cards rendered", evalKeys.includes("数据集") && evalKeys.includes("同事件对"), `${evalKeys.length} 张卡`);
const evalTables = $$("table.grid");
ok("evaluation sweep tables populated", evalTables.length >= 3, `${evalTables.length} 张表`);
ok("evaluation marks the production rows", $$("tr.sel").length >= 3, `${$$("tr.sel").length} 行生产配置`);
ok("evaluation end-to-end metrics rendered", evalKeys.includes("成对精确率") && evalKeys.includes("召回率"), evalKeys.join(" / "));

// Cross-run continuity block: the section must follow whatever the report JSON contains.
let reportHasCrossRun = false;
try {
  const headers = token ? { authorization: `Bearer ${token}` } : {};
  const payload = await (await fetch(new URL("/api/v1/evaluation", base), { headers })).json();
  reportHasCrossRun = Boolean(payload?.report?.clustering?.cross_run);
} catch {
  /* report probe optional; DOM checks below still run */
}
if (reportHasCrossRun) {
  ok("evaluation cross-run cards rendered", evalKeys.includes("跨侧成对精确率") && evalKeys.includes("切分"), evalKeys.slice(-8).join(" / "));
} else {
  ok("evaluation cross-run fallback note rendered", text(".panel").includes("没有跨运行接续测量"));
}

await clickTab("运维");
const statusChips = $$(".chip").filter((chip) => /^(backoff|due|healthy|degraded)/.test(chip.textContent.trim()));
ok("source health statuses rendered", statusChips.length >= 12, `${statusChips.length} 个信源状态`);
// The backoff/due chip only exists while some source is actually backing off, so
// asserting it unconditionally made the check depend on recent failures. Probe the
// API and assert the branch that applies (the chip path is pinned by the API test).
let healthSummary = null;
try {
  const auth = token ? { authorization: `Bearer ${token}` } : {};
  const health = await (await fetch(new URL("/api/v1/sources/health", base), { headers: auth })).json();
  healthSummary = health?.summary || null;
} catch {
  /* DOM checks below still run */
}
if (healthSummary && (healthSummary.backoff > 0 || healthSummary.due > 0)) {
  ok(
    "backoff or due chip visible",
    statusChips.some((chip) => /backoff|due/.test(chip.textContent)),
    `API backoff=${healthSummary.backoff} due=${healthSummary.due}`
  );
} else {
  ok(
    "backoff explanation rendered",
    window.document.body.textContent.includes("个信源已退避"),
    `API backoff=${healthSummary?.backoff ?? "?"} due=${healthSummary?.due ?? "?"}`
  );
}
ok("run history table populated", text("table.grid").includes("run") || $$("table.grid tbody tr").length > 0, `${$$("table.grid tbody tr").length} 行`);

// `:disabled="action"` with action === "" is true for boolean attributes, which silently
// disabled every mutating button once; this keeps that class of bug visible.
if (expectRole === "viewer") {
  // A viewer token must not see the mutating controls at all (the API would 403 them,
  // but hiding them is the point of the role).
  const anyRunButton = $$(".toolbar button").some((button) => button.textContent.includes("立即运行一次"));
  ok("viewer dashboard hides the run button", !anyRunButton, text(".toolbar"));
  ok("viewer dashboard shows the read-only hint", text(".panel").includes("只读"));
  const anyRetryButton = $$("button").some((button) => button.textContent.includes("立即重试"));
  ok("viewer dashboard hides source retry buttons", !anyRetryButton);
  const roleChip = $$(".topbar .chip").find((chip) => chip.textContent.includes("只读"));
  ok("viewer role chip visible in topbar", Boolean(roleChip), roleChip?.textContent.trim() || "");
} else {
  const runButton = $$(".toolbar button").find((button) => button.textContent.includes("立即运行一次"));
  ok("ops action button enabled when idle", Boolean(runButton) && !runButton.disabled);
  if (expectRole) {
    const roleChip = $$(".topbar .chip").find((chip) => chip.textContent.includes("操作者"));
    ok("operator role chip visible in topbar", Boolean(roleChip), roleChip?.textContent.trim() || "");
  }
}
const pausedChips = $$(".chip").filter((chip) => chip.textContent.trim() === "awaiting_approval");
if (pausedChips.length && expectRole !== "viewer") {
  const hasApprove = $$("button").some((button) => button.textContent.includes("批准并分析"));
  ok("paused run shows approve/reject buttons", hasApprove, `${pausedChips.length} 个待审批`);
}

console.log(failures.length ? `\n${failures.length} 项失败：${failures.join(", ")}` : "\n全部通过");
process.exit(failures.length ? 1 : 0);
