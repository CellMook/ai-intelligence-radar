"""Draft material for the evaluation dataset: real articles + near-duplicate candidates.

This tool deliberately produces **no labels**. It lists what is in the database and
which pairs look similar (title-token similarity and embedding cosine), so a human
(or a reviewed agent pass) can decide same-event / relevance in eval/dataset.yaml.

    .venv/bin/python scripts/draft_eval_dataset.py [--limit 120] [--pair-sim 0.45]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.embeddings import cosine_similarity
from app.graph.nodes import _title_clusters, normalize_articles
from app.models import Article
from app.storage.database import Database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--pair-sim", type=float, default=0.45, help="title-token similarity floor for candidate pairs")
    parser.add_argument("--db", default=None, help="override DATABASE_URL for this run")
    parser.add_argument("--emit-skeleton", default=None, help="write a label-ready YAML skeleton (no labels) to this path")
    args = parser.parse_args()

    if args.db:
        import os

        os.environ["DATABASE_URL"] = args.db
        get_settings.cache_clear()

    settings = get_settings()
    database = Database(settings.database_url)
    database.initialize()
    raw = [Article.model_validate(item) for item in database.list_articles(limit=args.limit)]
    raw = normalize_articles([article.model_dump(mode="json") for article in raw])
    parsed = [Article.model_validate(item) for item in raw]
    print(f"数据库文章（去重后）：{len(parsed)} 篇，数据库 {settings.database_url}\n")

    print("id                    rel  imp  kept-by-current-filter  category          source                     title")
    threshold = settings.min_relevance_score
    for article in sorted(parsed, key=lambda a: (-(a.relevance_score or 0), a.source_id)):
        kept = "Y" if (article.relevance_score or 0) >= threshold else "n"
        print(
            f"{article.id:21} {article.relevance_score or 0:4.2f} {article.importance_score or 0:4.2f} "
            f"{kept:21} {article.category:17} {article.source_id[:26]:26} {article.title[:72]}"
        )

    vectors = database.get_article_vectors(settings.embedding_model or "", [article.id for article in parsed])
    by_id = {article.id: article for article in parsed}

    if args.emit_skeleton:
        import yaml

        skeleton = {
            "version": 1,
            "articles": [
                {
                    "id": article.id,
                    "title": article.title,
                    "url": article.url,
                    "source_id": article.source_id,
                    "publisher_domain": article.publisher_domain,
                    "category": article.category,
                    "content": (article.content or "")[:300],
                    "relevance": None,  # human label: worth tracking?
                    "group": None,  # human label: same-event key, None means singleton
                    "origin": "real",
                }
                for article in sorted(parsed, key=lambda a: (a.category, a.title))
            ],
            "notes": "relevance/group 均为 None：由人工或经复核的 agent 判定后填写",
        }
        Path(args.emit_skeleton).write_text(
            yaml.safe_dump(skeleton, allow_unicode=True, sort_keys=False, width=100), encoding="utf-8"
        )
        print(f"骨架已写入 {args.emit_skeleton}（{len(parsed)} 篇，标签字段全部为 None）")

    print(f"\n嵌入向量可用：{len(vectors)} 篇（模型 {settings.embedding_model or '未配置'}）")

    print("\n候选同事件对（标题相似度 / 嵌入余弦），按相似度排序：")
    ids = sorted(by_id)
    pairs = []
    for index, left in enumerate(ids):
        for right in ids[index + 1 :]:
            title_sim = _similarity(by_id[left], by_id[right])
            vector_sim = None
            if settings.embedding_model:
                left_vector = vectors.get(left)
                right_vector = vectors.get(right)
                if left_vector and right_vector:
                    vector_sim = cosine_similarity(left_vector, right_vector)
            if title_sim >= args.pair_sim or (vector_sim or 0) >= 0.8:
                pairs.append((title_sim, vector_sim, left, right))
    for title_sim, vector_sim, left, right in sorted(pairs, key=lambda item: -(item[1] or item[0])):
        vector_text = f"{vector_sim:.3f}" if vector_sim is not None else "  -  "
        print(
            f"  title {title_sim:.3f}  vec {vector_text}  {left} {right}\n"
            f"    A: {by_id[left].title[:80]}\n    B: {by_id[right].title[:80]}"
        )
    print(f"\n候选对数量：{len(pairs)}")

    print("\n标题通道当前会直接合并的组（threshold 0.78）：")
    for group in _title_clusters(parsed):
        if len(group) > 1:
            print("  组：" + " | ".join(f"{article.id} {article.title[:40]}" for article in group))


def _similarity(left: Article, right: Article) -> float:
    from difflib import SequenceMatcher

    return SequenceMatcher(None, left.title.lower(), right.title.lower()).ratio()


if __name__ == "__main__":
    main()
