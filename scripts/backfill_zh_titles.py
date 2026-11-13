"""One-off maintenance: give pre-title_zh events a Chinese headline.

The analyze step now emits ``title_zh`` and event assembly prefers it. Events
stored before that change carry raw English source titles; this script asks
the same local model for a concise Chinese headline per event and updates the
stored payload. Event vectors are article-vector centroids (article text is
unchanged), so the semantic link index is deliberately not touched.

    .venv/bin/python scripts/backfill_zh_titles.py [--dry-run] [--limit N]

Uses the LLM endpoint from .env (local model; never proxied by design).
"""
import argparse
import asyncio
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.graph.nodes import _build_llm, _extract_json, _response_text

CJK = re.compile(r"[\u4e00-\u9fff]")
CONCURRENCY = 4


async def translate(model, semaphore, title: str, summary: str) -> str:
    prompt = (
        "为下面的技术事件生成一个不超过24字的中文标题，用于中文情报面板。\n"
        "产品名、版本号、论文缩写保留原文（例：vLLM v0.33.0 发布）；不得添加原文没有的信息。\n"
        '只输出JSON：{"title_zh": "..."}\n'
        f"原标题：{title}\n摘要：{summary[:200] or '（无摘要）'}"
    )
    async with semaphore:
        response = await model.ainvoke([
            ("system", "你是严谨的技术情报编辑。回复的第一个字符必须是 { ，最后一个字符必须是 } 。"),
            ("human", prompt),
        ])
    value = str(_extract_json(_response_text(response)).get("title_zh") or "").strip()
    return value[:80]


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写库")
    parser.add_argument("--limit", type=int, default=0, help="最多处理 N 条")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.llm_enabled:
        print("LLM_ENABLED=false：回填需要本地模型，先在 .env 打开", file=sys.stderr)
        return 2
    model = _build_llm(settings)

    conn = sqlite3.connect(settings.database_url.removeprefix("sqlite:///"))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, payload FROM events ORDER BY rowid").fetchall()
    targets = []
    for row in rows:
        payload = json.loads(row["payload"])
        if not CJK.search(str(payload.get("title") or "")):
            targets.append((row["id"], payload))
    if args.limit:
        targets = targets[: args.limit]
    print(f"事件 {len(rows)} 条，其中 {len(targets)} 条标题非中文；并发 {CONCURRENCY}")

    semaphore = asyncio.Semaphore(CONCURRENCY)
    failures = 0
    for index, (event_id, payload) in enumerate(targets, 1):
        try:
            zh = await translate(model, semaphore, payload["title"], str(payload.get("summary") or ""))
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            failures += 1
            print(f"  [{index}] {event_id} 失败：{type(exc).__name__}: {exc}")
            continue
        if not zh:
            failures += 1
            print(f"  [{index}] {event_id} 模型未给出标题，保留原文")
            continue
        print(f"  [{index}] {payload['title'][:48]!r} → {zh!r}")
        if not args.dry_run:
            payload["title"] = zh
            conn.execute("UPDATE events SET payload = ? WHERE id = ?", (json.dumps(payload, ensure_ascii=False), event_id))
    if not args.dry_run:
        conn.commit()

    # Second pass: reused analyses read title_zh from stored article payloads —
    # articles collected before this field existed would otherwise headline a
    # future event in English again. Copy the event's (now Chinese) headline
    # onto its articles' payloads; their source titles stay untouched.
    patched = 0
    event_titles = {
        row["id"]: str(json.loads(row["payload"]).get("title") or "")
        for row in conn.execute("SELECT id, payload FROM events")
    }
    for row in conn.execute("SELECT id, payload FROM articles"):
        payload = json.loads(row["payload"])
        if payload.get("title_zh"):
            continue
        zh = event_titles.get(str(payload.get("event_id") or "")) or ""
        if not (zh and CJK.search(zh)):
            continue
        payload["title_zh"] = zh[:80]
        patched += 1
        if not args.dry_run:
            conn.execute("UPDATE articles SET payload = ? WHERE id = ?", (json.dumps(payload, ensure_ascii=False), row["id"]))
    if not args.dry_run:
        conn.commit()
    conn.close()
    print(f"文章 payload 补中文标题：{patched} 条")
    print(f"完成：{len(targets) - failures}/{len(targets)} 条中文标题" + ("（dry-run，未写库）" if args.dry_run else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
