"""One-off maintenance: undo cross-event article sharing (found 2026-11-16).

Before the semantic channels grew a version guard, adjacent release notes
(v0.31/v0.32/v0.33 of one project) merged into a single stored event, and a
re-fetched old release minted a duplicate event after its owner aged out of
EVENT_LINK_DAYS. The pipeline now prevents both; this script repairs the data:

1. every article shared by several events is assigned to exactly one of them
   (event title whose version signature equals the article's wins; then title
   similarity; then the article payload's own ``event_id``; then the event
   with the earliest ``first_seen``);
2. events left without articles, or with an article set identical to a
   surviving event, are deleted (vectors included);
3. survivors get their derived fields (domains/owners/counts/first_seen/
   last_seen/importance/summary/category/reasons) recomputed exactly like
   ``_assemble_events`` does, and their event vectors recomputed as centroids
   of their articles' stored vectors.

    .venv/bin/python scripts/split_mislinked_events.py [--dry-run]

Back up data/radar.db before applying (no --apply flag: it writes unless dry-run).
"""
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.domains import registrable_domain
from app.embeddings import centroid
from app.graph.nodes import VERSION_RE
from app.publishers import load_publishers
from app.storage.database import Database


def version_sig(title: str) -> set[str]:
    return set(VERSION_RE.findall(str(title or "").lower()))


SUBTOKEN_RE = re.compile(r"[a-z0-9\u4e00-\u9fff]+")


def norm_tokens(title: str) -> set[str]:
    """Split on every non-alphanumeric boundary (langgraph-cli==0.4.42 -> {langgraph, cli, ...}),
    so titles written in different styles still overlap."""
    return {t for t in SUBTOKEN_RE.findall(str(title or "").lower()) if len(t) > 1}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不写库")
    args = parser.parse_args()

    settings = get_settings()
    db_path = settings.database_url.removeprefix("sqlite:///")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    events: dict[str, dict] = {}
    for row in conn.execute("SELECT id, payload FROM events"):
        events[row["id"]] = json.loads(row["payload"])
    articles: dict[str, dict] = {}
    for row in conn.execute("SELECT id, payload FROM articles"):
        articles[row["id"]] = json.loads(row["payload"])

    holders: dict[str, list[str]] = {}
    for event_id, payload in events.items():
        for article_id in payload.get("article_ids", []):
            holders.setdefault(str(article_id), []).append(event_id)
    shared = {aid: eids for aid, eids in holders.items() if len(eids) > 1}
    if not shared:
        print("没有共享文章，库是干净的")
        return 0
    print(f"共享文章 {len(shared)} 篇：")

    def event_title(event_id: str) -> str:
        return str(events[event_id].get("title") or "")

    owners: dict[str, str] = {}  # article_id -> chosen event_id
    for article_id, event_ids in sorted(shared.items()):
        article = articles.get(article_id) or {}
        sig = version_sig(article.get("title"))
        candidates = [eid for eid in event_ids if sig and version_sig(event_title(eid)) == sig]
        rule = "版本签名"
        if len(candidates) != 1:
            scored = sorted(
                event_ids,
                key=lambda eid: (
                    -jaccard(norm_tokens(event_title(eid)), norm_tokens(str(article.get("title") or ""))),
                    str(events[eid].get("first_seen") or "9999"),
                    eid,
                ),
            )
            candidates = scored[:1]
            rule = "标题相似度"
        owners[article_id] = candidates[0]
        print(f"  {article_id} {str(article.get('title'))[:48]!r} → 保留在 {candidates[0]}（{event_title(candidates[0])[:30]}，{rule}；原属 {event_ids}）")

    # Rebuild membership: unshared articles keep their single holder.
    membership: dict[str, list[str]] = {event_id: [] for event_id in events}
    for article_id, event_ids in holders.items():
        chosen = owners.get(article_id, event_ids[0])
        membership[chosen].append(article_id)

    publishers = load_publishers()
    survivors: dict[str, object] = {}  # survivor key -> event id, or the recomputed payload dict
    removed: set[str] = set()
    for event_id, payload in events.items():
        member_ids = sorted(membership[event_id])
        if not member_ids:
            removed.add(event_id)
            print(f"  空事件删除：{event_id}（{event_title(event_id)[:30]}）")
            continue
        survivor_key = str((tuple(member_ids), str(payload.get("title") or "")))
        kept = survivors.get(survivor_key)
        if kept is not None:
            kept_id = kept if isinstance(kept, str) else kept.get("id")
            removed.add(event_id)
            print(f"  重复事件删除：{event_id}（{event_title(event_id)[:30]}，与 {kept_id} 成员完全一致）")
            continue
        survivors[survivor_key] = event_id

        group = [articles[aid] for aid in member_ids if aid in articles]
        primary = max(group, key=lambda a: float(a.get("importance_score") or 0))
        domains = sorted({registrable_domain(a.get("publisher_domain") or "") for a in group if a.get("publisher_domain")})
        owners_list = publishers.owners_for(domains)
        stamps = [a.get("published_at") or a.get("fetched_at") for a in group if (a.get("published_at") or a.get("fetched_at"))]
        changed = set(member_ids) != set(payload.get("article_ids", []))
        if not changed:
            continue
        new_payload = dict(payload)
        new_payload["article_ids"] = member_ids
        new_payload["source_domains"] = domains
        new_payload["source_owners"] = owners_list
        new_payload["source_count"] = len(owners_list)
        new_payload["first_seen"] = min(payload.get("first_seen") or min(stamps), min(stamps)) if stamps else payload.get("first_seen")
        new_payload["last_seen"] = max(stamps)
        new_payload["importance_score"] = min(1.0, float(primary.get("importance_score") or 0) * 0.8 + min(len(owners_list), 4) * 0.05)
        new_payload["summary"] = primary.get("summary") or payload.get("summary") or ""
        new_payload["category"] = primary.get("category") or payload.get("category") or "general"
        new_payload["reasons"] = list(dict.fromkeys(
            list(primary.get("reasons") or []) + (["multiple_independent_publishers"] if len(owners_list) > 1 else [])
        ))
        survivors[survivor_key] = new_payload  # store payload for vector recompute
        print(f"  事件重组：{event_id}（{new_payload['title'][:30]}）成员 {payload.get('article_ids')} → {member_ids}")

    if args.dry_run:
        print(f"dry-run：删除 {len(removed)} 个事件，重组若干事件成员（未写库）")
        return 0

    changed_payloads = [value for value in survivors.values() if isinstance(value, dict)]
    for payload in changed_payloads:
        conn.execute(
            "UPDATE events SET source_count=?, importance_score=?, last_seen=?, payload=? WHERE id=?",
            (
                payload.get("source_count", 0), payload.get("importance_score", 0),
                payload.get("last_seen"), json.dumps(payload, ensure_ascii=False), payload["id"],
            ),
        )
    for article_id, event_id in owners.items():
        payload = articles.get(article_id)
        if payload is not None and payload.get("event_id") != event_id:
            payload["event_id"] = event_id
            conn.execute(
                "UPDATE articles SET payload=? WHERE id=?",
                (json.dumps(payload, ensure_ascii=False), article_id),
            )
    conn.commit()
    conn.close()

    database = Database(settings.database_url)
    database.initialize()
    database.delete_events(sorted(removed))

    if settings.embedding_enabled and settings.embedding_model:
        member_ids = sorted({aid for payload in changed_payloads for aid in payload["article_ids"]})
        vectors = database.get_article_vectors(settings.embedding_model, member_ids)
        recompute: dict[str, list[float]] = {}
        last_seen: dict[str, str] = {}
        for payload in survivors.values():
            if not isinstance(payload, dict):
                continue
            group_vectors = [vectors[aid] for aid in payload["article_ids"] if aid in vectors]
            if group_vectors:
                center = centroid(group_vectors)
                if center:
                    recompute[str(payload["id"])] = center
                    last_seen[str(payload["id"])] = str(payload.get("last_seen") or "")
        if recompute:
            database.upsert_event_vectors(settings.embedding_model, recompute, last_seen)
        print(f"事件向量重算：{len(recompute)} 个（质心来自文章向量）")
    print(f"完成：删除 {len(removed)} 个事件；{len(owners)} 篇文章唯一归属")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
