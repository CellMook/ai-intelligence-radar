"""Build eval/dataset.yaml from eval/labels.yaml + the live database.

labels.yaml is the only hand-written judgement file: it lists ids, same-event groups and
the constructed cross-source copies. This script copies each real article's title/url/body
verbatim out of the database (so the eval set cannot drift from what the pipeline saw),
appends the constructed copies, and writes one self-contained dataset the evaluator can
run without a database.

    .venv/bin/python scripts/build_eval_dataset.py [--labels eval/labels.yaml]
                                                   [--out eval/dataset.yaml] [--db URL]
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.domains import registrable_domain
from app.graph.nodes import normalize_url
from app.models import Article
from app.storage.database import Database

REQUIRED_LABEL_KEYS = ("version", "not_relevant", "groups")


def load_labels(path: Path) -> dict:
    labels = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(labels, dict):
        raise SystemExit(f"{path} 不是映射结构")
    missing = [key for key in REQUIRED_LABEL_KEYS if key not in labels]
    if missing:
        raise SystemExit(f"{path} 缺少键：{missing}")
    return labels


def fetch_real_articles(database: Database, limit: int) -> dict[str, dict]:
    """id -> article payload, after URL/publisher normalization but without cross-article dedup.

    ``normalize_articles`` intentionally drops duplicate URLs *within one collection
    window*. The evaluation set must not drop them: the same release fetched by two
    adapters in different runs is exactly the cross-run duplicate case we measure.
    """
    result: dict[str, dict] = {}
    for row in database.list_articles(limit=limit):
        try:
            article = Article.model_validate(row)
            article.url = normalize_url(article.url)
            if not article.publisher_domain:
                article.publisher_domain = registrable_domain(urlparse(article.url).hostname or "")
        except Exception:  # noqa: BLE001, S112 - malformed stored payloads are skipped, not fatal
            continue
        result[str(article.id)] = article.model_dump(mode="json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default=str(ROOT / "eval" / "labels.yaml"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "dataset.yaml"))
    parser.add_argument("--db", default=None, help="override DATABASE_URL for this run")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    if args.db:
        import os

        os.environ["DATABASE_URL"] = args.db
        get_settings.cache_clear()

    labels = load_labels(Path(args.labels))
    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    real = fetch_real_articles(database, args.limit)

    not_relevant = set(labels["not_relevant"])
    group_of: dict[str, str] = {}
    for key, members in labels["groups"].items():
        for member in members:
            group_of[member] = key

    constructed = {str(item["id"]): item for item in labels.get("synthetic_articles", [])}
    for cid, item in constructed.items():
        if item["of"] not in real:
            raise SystemExit(f"构造副本 {cid} 引用的真实文章 {item['of']} 不在数据库里")

    missing = sorted(set(labels["not_relevant"]) - set(real))
    missing += sorted(set(group_of) - set(real) - set(constructed))
    if missing:
        raise SystemExit(f"标签引用了数据库里不存在的 id：{missing}")

    articles: list[dict] = []
    for article_id in sorted(real):
        row = real[article_id]
        payload = Article.model_validate(row).model_dump(mode="json")
        articles.append(
            {
                "id": payload["id"],
                "title": payload["title"],
                "url": payload["url"],
                "source_id": payload["source_id"],
                "source_name": payload["source_name"],
                "publisher_domain": payload["publisher_domain"],
                "category": payload["category"],
                "published_at": payload["published_at"],
                "content": payload["content"],
                "summary": payload["summary"] or "",
                "relevance": article_id not in not_relevant,
                "group": group_of.get(article_id),
                "origin": "real",
            }
        )

    for article_id in sorted(constructed):
        item = constructed[article_id]
        source = real[item["of"]]
        articles.append(
            {
                "id": article_id,
                "title": item["title"],
                "url": item["url"],
                "source_id": item["source_id"],
                "source_name": item.get("source_name")
                or item["source_id"].split(":", 1)[-1].replace("_", " "),
                "publisher_domain": item["publisher_domain"],
                "category": item["category"],
                # Constructed copies inherit the original publish time: a duplicate arrives
                # roughly when the story does, and clustering must not depend on it anyway.
                "published_at": source["published_at"],
                "content": item["content"],
                "summary": "",
                "relevance": item["of"] not in not_relevant,
                "group": group_of.get(article_id),
                "origin": "constructed",
            }
        )

    used_ids = {article["id"] for article in articles}
    for pair in labels.get("hard_negatives", []):
        if not set(pair) <= used_ids:
            raise SystemExit(f"hard_negative {pair} 引用了数据集中不存在的 id")

    raw_cross_run = labels.get("cross_run") or {}
    cross_history = [str(item) for item in (raw_cross_run.get("history") or [])]
    cross_current = [str(item) for item in (raw_cross_run.get("current") or [])]
    if raw_cross_run and (set(cross_history) & set(cross_current)):
        raise SystemExit("cross_run 的 history/current 不能重叠")
    cross_missing = sorted((set(cross_history) | set(cross_current)) - used_ids)
    if cross_missing:
        raise SystemExit(f"cross_run 引用了数据集中不存在的 id：{cross_missing}")
    cross_history_set, cross_current_set = set(cross_history), set(cross_current)
    cross_same_event_pairs = sum(
        1
        for members in labels["groups"].values()
        for left, right in combinations(members, 2)
        if (left in cross_history_set and right in cross_current_set)
        or (right in cross_history_set and left in cross_current_set)
    )

    dataset = {
        "version": labels["version"],
        "created": labels.get("created"),
        "labeler": labels.get("labeler"),
        "source_database": settings.database_url,
        "criteria": labels.get("criteria"),
        "articles": articles,
        "groups": {key: sorted(members) for key, members in labels["groups"].items()},
        "hard_negatives": [list(pair) for pair in labels.get("hard_negatives", [])],
        "cross_run": {"history": sorted(cross_history), "current": sorted(cross_current)},
        "stats": {
            "articles": len(articles),
            "real": sum(1 for article in articles if article["origin"] == "real"),
            "constructed": len(constructed),
            "relevant": sum(1 for article in articles if article["relevance"]),
            "not_relevant": sum(1 for article in articles if not article["relevance"]),
            "event_groups": len(labels["groups"]),
            "multi_member_groups": sum(1 for members in labels["groups"].values() if len(members) > 1),
            "same_event_pairs": sum(
                len(members) * (len(members) - 1) // 2 for members in labels["groups"].values()
            ),
            "hard_negative_pairs": len(labels.get("hard_negatives", [])),
            "cross_run_history": len(cross_history),
            "cross_run_current": len(cross_current),
            "cross_run_same_event_pairs": cross_same_event_pairs,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(dataset, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")
    print(f"已写出 {out}")
    for key, value in dataset["stats"].items():
        print(f"  {key:22} {value}")


if __name__ == "__main__":
    main()
