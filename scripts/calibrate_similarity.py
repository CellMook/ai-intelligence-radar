"""Measure embedding similarity between stored articles to calibrate clustering thresholds.

Usage (from the project root):
    python -m scripts.calibrate_similarity [--limit 80] [--model qwen3-embedding:0.6b]

Requires an OpenAI-compatible embedding endpoint configured in .env
(EMBEDDING_BASE_URL / EMBEDDING_MODEL). Prints the similarity distribution and
the highest-similarity pairs, split by same-domain vs cross-domain, so the
semantic-link thresholds in configs can be chosen from measurement, not guesswork.
"""

import argparse
import asyncio
import json
import sys

from app.config import get_settings
from app.embeddings import EmbeddingClient, cosine_similarity, embedding_text
from app.storage.database import Database


def _load_articles(db: Database, limit: int) -> list[dict]:
    with db.connection() as conn:
        rows = conn.execute("SELECT payload FROM articles ORDER BY importance_score DESC LIMIT ?", (limit,)).fetchall()
    return [json.loads(row["payload"]) for row in rows]


async def main() -> int:
    parser = argparse.ArgumentParser(description="calibrate semantic-link thresholds")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    settings = get_settings()
    model = args.model or settings.embedding_model
    client = EmbeddingClient(
        base_url=settings.embedding_base_url,
        model=model,
        api_key=settings.embedding_api_key,
        timeout=max(settings.embedding_timeout, 120.0),
    )
    db = Database(settings.database_url)
    await asyncio.to_thread(db.initialize)
    articles = _load_articles(db, args.limit)
    if len(articles) < 2:
        print("not enough stored articles", file=sys.stderr)
        return 1

    texts = [embedding_text(a.get("title", ""), a.get("summary", ""), a.get("content", "")) for a in articles]
    print(f"embedding {len(texts)} articles with {model} ...")
    vectors = await client.embed(texts)
    print(f"dim={len(vectors[0])}")

    pairs: list[tuple[float, dict, dict]] = []
    for i in range(len(articles)):
        for j in range(i + 1, len(articles)):
            pairs.append((cosine_similarity(vectors[i], vectors[j]), articles[i], articles[j]))
    pairs.sort(key=lambda item: item[0], reverse=True)

    values = [score for score, _, _ in pairs]
    print(f"pairs={len(values)} max={values[0]:.3f} p99={values[len(values)//100]:.3f} "
          f"p90={values[len(values)//10]:.3f} median={values[len(values)//2]:.3f}")
    for threshold in (0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5):
        cross = sum(1 for score, a, b in pairs if score >= threshold and a.get("publisher_domain") != b.get("publisher_domain"))
        total = sum(1 for score, _, _ in pairs if score >= threshold)
        print(f"  >= {threshold:.2f}: {total:4} pairs ({cross:4} cross-domain)")

    print("\n--- top 25 pairs ---")
    for score, a, b in pairs[:25]:
        same = "same" if a.get("publisher_domain") == b.get("publisher_domain") else "CROSS"
        print(f"{score:.3f} [{same}] {a.get('title','')[:48]!r} <> {b.get('title','')[:48]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
