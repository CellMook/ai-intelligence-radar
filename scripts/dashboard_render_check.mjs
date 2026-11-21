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
const requests = [];
window.fetch = (path, init) => {
  const url = new URL(path, base);
  requests.push(url);
  return fetch(url, init);
};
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

for (let attempt = 0; attempt < 50 && !window.document.querySelector(".radar-coverage"); attempt++) {
  await new Promise((resolve) => setTimeout(resolve, 100));
}

console.log(`\nrender check against ${base}`);
ok("mounted without errors", !window.JSDOM_ERROR, text(".banner.error"));
ok("alert strip consistent with unfinished runs", $$(".alerts .alert").length <= 3);
{
  const appSrc = await (await fetch(`${base}/app.js`)).text();
  const build = appSrc.match(/const BUILD = "([^"]+)"/);
  const stamp = window.document.querySelector("#app")?.getAttribute("data-build");
  ok("served page and script share one build stamp", !!build && stamp === build[1], `${stamp} vs ${build?.[1]}`);
}
const headers = token ? { authorization: "Bearer " + token } : {};
const read = async (path) => (await fetch(new URL(path, base), { headers })).json();
const change = async (selector, value) => {
  const control = window.document.querySelector(selector);
  control.value = value;
  control.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle(250);
};

const health = await read("/api/v1/health");
const banner = window.document.querySelector(".radar-coverage");
ok("coverage follows the stale verdict", Boolean(banner?.classList.contains(health.freshness.stale ? "error" : "fresh")));
ok("scan and collection times are separate", banner?.textContent.includes("最近扫描") && banner?.textContent.includes("有效采集"));
if (health.freshness.coverage) {
  const { succeeded, configured } = health.freshness.coverage;
  ok("coverage reports the measured source count", banner?.textContent.includes(succeeded + " / " + configured));
}

const rows = () => $$(".radar-row");
const pageMatches = (page) => rows().length === page.items.length &&
  rows().every((row, i) => row.dataset.itemId === page.items[i].id);
const clickReader = async (label) => {
  $$(".radar-switch button").find((button) => button.textContent.includes(label)).click();
  await settle(300);
};
const trusted24 = await read("/api/v1/events?limit=30&sort=recent&tier=trusted&hours=24");
ok("home opens radar's own trusted events from the last 24 hours",
  text(".radar-switch button[aria-pressed=true] span") === "可信事件" && pageMatches(trusted24));
const curated = await read("/api/v1/aihot/selected");
if (curated.enabled) {
  await clickReader("AIHOT 精选");
  ok("Chinese selection reads the current AIHOT snapshot", pageMatches(curated));
  if (curated.items.length) {
    ok("selection shows source and reading links", Boolean(window.document.querySelector(".edition-reading-links a")));
  }
  await clickReader("可信事件");
  ok("returning from AIHOT restores the radar event list", pageMatches(trusted24));
}

await change('select[aria-label="时间范围"]', "0");
const all = await read("/api/v1/events?limit=30&sort=recent&tier=trusted");
ok("archive switches to the full trust-filtered library", pageMatches(all));
ok("pagination follows the filtered total", Boolean($$(".radar-footer button").length) === (all.items.length < all.total));

if (all.items.length) {
  if (rows().length > 1) rows()[1].click();
  const event = all.items[Math.min(all.items.length - 1, 1)];
  await settle(300);
  const detail = await read("/api/v1/events/" + encodeURIComponent(event.id));
  ok("selected event fetches its own evidence", Boolean(text("#radar-detail-title")) &&
    $$(".radar-evidence li").length === detail.articles.length);
  ok("detail fetch never downloads the global article list", requests.every((url) => url.pathname !== "/api/v1/articles"));
}

await change('select[aria-label="排序方式"]', "importance");
ok("importance order is the server's",
  pageMatches(await read("/api/v1/events?limit=30&sort=importance&tier=trusted")));

const topic = window.document.querySelector('select[aria-label="按主题筛选"] option:nth-child(2)');
if (topic) {
  await change('select[aria-label="按主题筛选"]', topic.value);
  ok("topic filter is applied by the server",
    pageMatches(await read("/api/v1/events?limit=30&sort=importance&tier=trusted&category=" + encodeURIComponent(topic.value))));
  await change('select[aria-label="按主题筛选"]', "");
}

$$(".radar-switch button").find((button) => button.textContent.includes("待核实线索")).click();
await settle(300);
ok("unverified leads use their own query",
  pageMatches(await read("/api/v1/events?limit=30&sort=importance&tier=unverified")));

const search = window.document.querySelector('input[type="search"]');
search.value = "zzz-不会命中";
search.dispatchEvent(new window.Event("input"));
await settle(850);
ok("server-backed search can show an empty result", rows().length === 0 && Boolean(window.document.querySelector(".radar-empty p")));
search.value = "";
search.dispatchEvent(new window.Event("input"));
await settle(650);

ok("auto-refresh stream connected", $$(".topbar .chip.ok").some((chip) => chip.textContent.includes("自动刷新")));

// Theme choice is applied before mounting and persisted.
const themeBtn = window.document.querySelector(".theme-btn");
ok("theme toggle present", Boolean(themeBtn), themeBtn?.textContent.trim());
themeBtn.click();
await settle(50);
const theme1 = window.document.documentElement.getAttribute("data-theme");
themeBtn.click();
await settle(50);
const theme2 = window.document.documentElement.getAttribute("data-theme");
ok(
  "theme cycles light → dark → system and persists",
  theme1 === "dark" && theme2 === "auto" && window.localStorage.getItem("radar_theme") === "auto",
  `${theme1} → ${theme2}`
);

await clickTab("简报");
const briefs = await read("/api/v1/briefs");
ok("brief renders the stored markdown or an empty state", briefs.items.length
  ? Boolean(window.document.querySelector(".brief h2"))
  : Boolean(window.document.querySelector(".panel .empty")));

await clickTab("系统状态");
await clickTab("LLM 用量");
const llmRows = $$("table.grid tbody tr");
const runIndex = await read("/api/v1/runs?limit=20");
ok("LLM usage handles runs without model metadata", llmRows.length === runIndex.items.filter((run) => run.stats?.llm).length);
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

// Provenance tiering: the tab must surface the rule-vs-annotation agreement, and the
// matrix may only colour cells where expected == predicted.
let reportHasEvidence = false;
try {
  const headers = token ? { authorization: `Bearer ${token}` } : {};
  const payload = await (await fetch(new URL("/api/v1/evaluation", base), { headers })).json();
  reportHasEvidence = Boolean(payload?.report?.evidence);
} catch {
  /* report probe optional; DOM checks below still run */
}
if (reportHasEvidence) {
  ok("evaluation evidence cards rendered", evalKeys.includes("规则准确率") && evalKeys.includes("错例"));
  const matrix = $$("table.grid").find((table) => (table.querySelector("th")?.textContent || "").includes("期望"));
  ok("evidence confusion matrix rendered", !!matrix && $$("table.grid").length >= 4, `${$$("table.grid").length} 张表`);
  if (matrix) {
    const diag = Array.from(matrix.querySelectorAll("tbody td.diag"));
    ok(
      "confusion matrix highlights only agreeing cells",
      diag.length > 0 && diag.every((cell) => Number(cell.textContent) > 0),
      `${diag.length} 个对角格`
    );
  }
} else {
  ok("evaluation evidence fallback note rendered", text(".panel").includes("没有出处分级测量"));
}

await clickTab("信源与运行");
const statusChips = $$(".chip").filter((chip) => /^(backoff|due|healthy|degraded)/.test(chip.textContent.trim()));
ok("source health statuses rendered", statusChips.length === (await read("/api/v1/sources/health")).items.length);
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
