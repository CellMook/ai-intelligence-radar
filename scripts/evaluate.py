"""Precision / recall measurement for the filter pass and the event-clustering passes.

Everything here calls the same functions the pipeline uses (rule_relevance, _title_clusters,
_semantic_link), against the labelled eval/dataset.yaml, so a threshold change becomes a
measured decision instead of a guess.

    .venv/bin/python scripts/evaluate.py                     # sweeps, no chat-model calls
    .venv/bin/python scripts/evaluate.py --llm               # also score the model-verifier band
    .venv/bin/python scripts/evaluate.py --no-embedding      # title pass only (fully offline)

Embeddings are taken from eval/.vector_cache.json when present (keyed by model + text hash),
otherwise computed once from EMBEDDING_BASE_URL; the live database is never touched.
"""

import argparse
import asyncio
import hashlib
import json
import sys
import tempfile
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.embeddings import EmbeddingClient, centroid, embedding_text
from app.evidence import TIERS, classify_article, load_evidence_policy
from app.graph.nodes import (
    _all_pairs_above,
    _assemble_events,
    _compile_keywords,
    _event_centroids,
    _greedy_pairs,
    _new_llm_metrics,
    _semantic_link,
    _title_clusters,
    load_source_config,
    rule_relevance,
)
from app.models import Article
from app.storage.database import Database

DEFAULT_TITLE_GRID = [0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.85, 0.90, 0.95]
DEFAULT_AUTO_GRID = [0.80, 0.85, 0.90, 0.95, 0.98, 1.01]  # 1.01 disables the semantic pass
LABEL_FIELDS = ("relevance", "group", "origin", "evidence_tier_expected")


# --- dataset ------------------------------------------------------------------


def load_dataset(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload.get("articles"):
        raise SystemExit(f"{path} 不是有效的评测数据集（缺 articles）")
    return payload


def split_dataset(dataset: dict[str, Any]) -> tuple[list[Article], dict[str, dict[str, Any]]]:
    """Articles the pipeline would see, plus the label fields kept aside."""
    articles: list[Article] = []
    labels: dict[str, dict[str, Any]] = {}
    for row in dataset["articles"]:
        rest = {key: row.pop(key, None) for key in LABEL_FIELDS}
        articles.append(Article.model_validate(row))
        labels[row["id"]] = rest
    return articles, labels


def gold_pairs(dataset: dict[str, Any]) -> set[frozenset[str]]:
    return {
        frozenset(pair)
        for members in (dataset.get("groups") or {}).values()
        for pair in combinations(members, 2)
    }


def predicted_pairs(clusters: list[list[Article]]) -> set[frozenset[str]]:
    return {
        frozenset((left.id, right.id))
        for group in clusters
        for left, right in combinations(group, 2)
    }


# --- metrics ------------------------------------------------------------------


def prf(predicted: set[Any], gold: set[Any]) -> dict[str, Any]:
    tp, fp, fn = len(predicted & gold), len(predicted - gold), len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate_filter(
    articles: list[Article],
    labels: dict[str, dict[str, Any]],
    include: list[str],
    exclude: list[str],
    thresholds: list[float],
) -> tuple[list[dict[str, Any]], list[tuple[Article, float]]]:
    """Keyword filter as a binary classifier over "should this article be tracked?"."""
    include_patterns, exclude_patterns = _compile_keywords(include), _compile_keywords(exclude)
    scored = [
        (article, rule_relevance(article, include, exclude, include_patterns, exclude_patterns)[0])
        for article in articles
    ]
    gold = {article.id for article in articles if labels[article.id]["relevance"]}
    rows = []
    for threshold in thresholds:
        predicted = {article.id for article, score in scored if score >= threshold}
        row = {"threshold": threshold, "kept": len(predicted)}
        row.update(prf(predicted, gold))
        rows.append(row)
    return rows, scored


def filter_errors(
    scored: list[tuple[Article, float]], labels: dict[str, dict[str, Any]], threshold: float
) -> tuple[list[str], list[str]]:
    """(dropped-but-relevant, kept-but-irrelevant) at one operating point, human readable."""
    misses, noise = [], []
    for article, score in scored:
        tracked = labels[article.id]["relevance"]
        if tracked and score < threshold:
            misses.append(f"{article.source_id} ｜ {article.title[:60]} ｜ 得分 {score:.2f}")
        elif not tracked and score >= threshold:
            noise.append(f"{article.source_id} ｜ {article.title[:60]} ｜ 得分 {score:.2f}")
    return misses, noise


# --- evidence provenance ------------------------------------------------------


def evaluate_evidence(
    articles: list[Article], labels: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Score the deterministic provenance tiering against the hand labels.

    Only labelled articles are scored. The confusion matrix keeps every tier,
    including zero rows, so a missing label class is visible rather than hidden
    by a compact table.
    """
    policy = load_evidence_policy()
    expected = {article.id: labels[article.id].get("evidence_tier_expected") for article in articles}
    labelled = [article for article in articles if expected[article.id]]
    confusion = {want: dict.fromkeys(TIERS, 0) for want in TIERS}
    errors: list[dict[str, Any]] = []
    correct = 0
    for article in labelled:
        verdict = classify_article(article, policy)
        want = str(expected[article.id])
        confusion[want][verdict.tier] += 1
        if verdict.tier == want:
            correct += 1
        else:
            errors.append(
                {
                    "id": article.id,
                    "title": article.title,
                    "url": article.url,
                    "source_id": article.source_id,
                    "expected": want,
                    "predicted": verdict.tier,
                    "reason": verdict.reason,
                    "flags": list(verdict.flags),
                }
            )
    return {
        "labelled": len(labelled),
        "correct": correct,
        "accuracy": correct / len(labelled) if labelled else 0.0,
        "confusion": confusion,
        "errors": errors,
    }


# --- clustering ---------------------------------------------------------------


async def vectors_for(
    articles: list[Article], model: str, cache_path: Path, allow_network: bool
) -> tuple[dict[str, list[float]], int]:
    """Vectors from the on-disk cache, embedding only what is missing.

    Cache keys are model + sha256 of the embedded text, so a changed title/summary or a
    different model invalidates exactly the affected entries.
    """
    cache: dict[str, list[float]] = {}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    keys = {
        article.id: f"{model}\n{hashlib.sha256(_embed_input(article).encode()).hexdigest()}"
        for article in articles
    }
    vectors = {article_id: cache[key] for article_id, key in keys.items() if key in cache}
    missing = [article for article in articles if article.id not in vectors]
    if not missing or not allow_network:
        return vectors, 0

    settings = get_settings()
    client = EmbeddingClient(
        base_url=settings.embedding_base_url,
        model=model,
        api_key=settings.embedding_api_key,
        timeout=settings.embedding_timeout,
        batch_size=settings.embedding_batch_size,
    )
    fresh = await client.embed([_embed_input(article) for article in missing])
    for article, vector in zip(missing, fresh):
        vectors[article.id] = vector
        cache[keys[article.id]] = vector
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return vectors, len(missing)


def _embed_input(article: Article) -> str:
    return embedding_text(article.title, article.summary, article.content)


def _semantic_settings(
    auto_threshold: float,
    review_threshold: float,
    model: str,
    use_llm: bool,
    link_days: int | None = None,
):
    updates = {
        "semantic_auto_threshold": auto_threshold,
        "semantic_review_threshold": review_threshold,
        "embedding_model": model,
        # review pairs are what the chat model decides; zero means "do not ask it".
        "semantic_max_review_pairs": 30 if use_llm else 0,
    }
    if link_days is not None:
        updates["event_link_days"] = link_days
    return get_settings().model_copy(update=updates)


async def semantic_clusters(
    parsed: list[Article],
    vectors: dict[str, list[float]],
    title_threshold: float,
    auto_threshold: float,
    review_threshold: float,
    use_llm: bool,
    model: str,
) -> tuple[list[list[Article]], dict[str, Any]]:
    """Title clusters, then the real semantic pass with one threshold overridden."""
    settings = _semantic_settings(auto_threshold, review_threshold, model, use_llm)
    clusters = _title_clusters(parsed, title_threshold)
    # Same shape cluster_node builds, so _semantic_link only has to fill in what it observes.
    centroids = [centroid([vectors[article.id] for article in group if article.id in vectors]) for group in clusters]
    greedy = _greedy_pairs(_all_pairs_above(centroids, review_threshold))
    info: dict[str, Any] = {
        "enabled": True,
        "clusters_after_title": len(clusters),
        "auto_linked": 0,
        "reviewed_pairs": 0,
        "review_band_pairs": sum(1 for _left, _right, score in greedy if score < auto_threshold),
        "rounds": 0,
        "model_linked": 0,
        "model_rejected": 0,
        "history_auto_linked": 0,
        "history_model_linked": 0,
        "vectors_new": 0,
        "vectors_cached": len(vectors),
        "decisions": [],
        "thresholds": {"review": review_threshold, "auto": auto_threshold},
    }
    with tempfile.TemporaryDirectory() as tmp:
        database = Database(f"sqlite:///{Path(tmp) / 'eval-vectors.db'}")
        database.initialize()
        merged, _history = await _semantic_link(
            settings, clusters, vectors, [], database, _new_llm_metrics(), [], info
        )
    return merged, info


async def _semantic_row(
    articles: list[Article],
    gold: set[frozenset[str]],
    vectors: dict[str, list[float]],
    title_threshold: float,
    auto_threshold: float,
    review_threshold: float,
    use_llm: bool,
    model: str,
) -> tuple[dict[str, Any], list[list[Article]], dict[str, Any]]:
    merged, info = await semantic_clusters(
        articles, vectors, title_threshold, auto_threshold, review_threshold, use_llm, model
    )
    row = {
        "auto_threshold": auto_threshold,
        "auto_linked": info["auto_linked"],
        "rounds": info.get("rounds", 0),
        "review_band_pairs": info.get("review_band_pairs", 0),
        "reviewed_pairs": info["reviewed_pairs"],
        "model_linked": info["model_linked"],
        "model_rejected": info["model_rejected"],
        "clusters": len(merged),
    }
    row.update(prf(predicted_pairs(merged), gold))
    return row, merged, info


# --- cross-run continuity ------------------------------------------------------


def _one_in_each(left: str, right: str, left_set: set[str], right_set: set[str]) -> bool:
    return (left in left_set and right in right_set) or (right in left_set and left in right_set)


def cross_run_pairs(dataset: dict[str, Any], history_ids: set[str], current_ids: set[str]) -> set[frozenset[str]]:
    """Gold pairs whose two articles come from opposite sides of the history/current split."""
    return {
        frozenset(pair)
        for members in (dataset.get("groups") or {}).values()
        for pair in combinations(members, 2)
        if _one_in_each(pair[0], pair[1], history_ids, current_ids)
    }


def predicted_cross_run_pairs(
    events: list[dict[str, Any]], history_ids: set[str], current_ids: set[str]
) -> set[frozenset[str]]:
    """Pairs formed when one current cluster is attached to one stored history event."""
    predicted: set[frozenset[str]] = set()
    for event in events:
        members = {str(item) for item in event.get("article_ids") or []}
        for left in members & history_ids:
            for right in members & current_ids:
                predicted.add(frozenset((left, right)))
    return predicted


async def evaluate_cross_run(
    articles: list[Article],
    dataset: dict[str, Any],
    vectors: dict[str, list[float]],
    title_threshold: float,
    auto_threshold: float,
    review_threshold: float,
    use_llm: bool,
    model: str,
) -> dict[str, Any] | None:
    """Score production's history-linking path: stored events first, current run second."""
    split = dataset.get("cross_run") or {}
    history_ids = {str(item) for item in split.get("history") or []}
    current_ids = {str(item) for item in split.get("current") or []}
    if not history_ids or not current_ids or not vectors:
        return None

    by_id = {article.id: article for article in articles}
    history_articles = [by_id[item] for item in split.get("history") or [] if item in by_id]
    current_articles = [by_id[item] for item in split.get("current") or [] if item in by_id]
    if not history_articles or not current_articles:
        return None

    history_merged, history_info = await semantic_clusters(
        history_articles, vectors, title_threshold, auto_threshold, review_threshold, use_llm, model
    )
    _updated, history_events, _merge_info = _assemble_events(history_merged, known_events=[])

    # The dataset is a frozen snapshot: production's SEMANTIC history-link window
    # (EVENT_LINK_DAYS) slides past the fixed history articles as real time advances, so
    # the cross-run measurement widens it and scores link *quality*, not window policy.
    settings = _semantic_settings(auto_threshold, review_threshold, model, use_llm, link_days=3650)
    current_clusters = _title_clusters(current_articles, title_threshold)
    info: dict[str, Any] = {
        "enabled": True,
        "clusters_after_title": len(current_clusters),
        "auto_linked": 0,
        "reviewed_pairs": 0,
        "review_band_pairs": 0,
        "rounds": 0,
        "model_linked": 0,
        "model_rejected": 0,
        "history_auto_linked": 0,
        "history_model_linked": 0,
        "vectors_new": 0,
        "vectors_cached": len(vectors),
        "decisions": [],
        "thresholds": {"review": review_threshold, "auto": auto_threshold, "link_days": 3650},
    }
    with tempfile.TemporaryDirectory() as tmp:
        database = Database(f"sqlite:///{Path(tmp) / 'eval-history.db'}")
        database.initialize()
        database.save_results(
            [],
            history_events,
            "eval-cross-run",
            datetime.now(UTC).isoformat(),
            {"source": "cross-run evaluation", "history_clusters": len(history_merged)},
            [],
        )
        event_vectors = _event_centroids(history_events, vectors)
        database.upsert_event_vectors(
            model,
            event_vectors,
            {event["id"]: event.get("last_seen") or "" for event in history_events},
        )
        merged_current, history_links = await _semantic_link(
            settings,
            current_clusters,
            vectors,
            history_events,
            database,
            _new_llm_metrics(),
            [],
            info,
        )
        _updated, final_events, merge_info = _assemble_events(
            merged_current, history_events, history_links
        )

    predicted = predicted_cross_run_pairs(final_events, history_ids, current_ids)
    gold = cross_run_pairs(dataset, history_ids, current_ids)
    hard = {
        frozenset(pair)
        for pair in dataset.get("hard_negatives") or []
        if _one_in_each(str(pair[0]), str(pair[1]), history_ids, current_ids)
    }
    titles = {article.id: article.title for article in articles}
    return {
        "history_articles": len(history_articles),
        "current_articles": len(current_articles),
        "history_events": len(history_events),
        "history_info": history_info,
        "info": info,
        "merge_info": merge_info,
        "metrics": prf(predicted, gold),
        "hard_negative_cross_pairs": len(hard),
        "linked_pairs": [_describe_pair(pair, titles) for pair in sorted(gold & predicted, key=_pair_sort_key)],
        "false_merges": [
            _describe_pair(pair, titles) for pair in sorted(hard & predicted, key=_pair_sort_key)
        ],
        "extra_merges": [
            _describe_pair(pair, titles) for pair in sorted(predicted - gold - hard, key=_pair_sort_key)
        ],
        "missed_links": [_describe_pair(pair, titles) for pair in sorted(gold - predicted, key=_pair_sort_key)],
    }


async def evaluate_clustering(
    articles: list[Article],
    dataset: dict[str, Any],
    vectors: dict[str, list[float]],
    title_grid: list[float],
    auto_grid: list[float],
    review_threshold: float,
    use_llm: bool,
    model: str,
) -> dict[str, Any]:
    gold = gold_pairs(dataset)
    titles = {article.id: article.title for article in articles}
    title_rows = []
    for threshold in title_grid:
        row = {"threshold": threshold}
        row.update(prf(predicted_pairs(_title_clusters(articles, threshold)), gold))
        title_rows.append(row)

    settings = get_settings()
    semantic_rows = []
    for auto in auto_grid:
        if not vectors:
            break
        row, _merged, _info = await _semantic_row(
            articles, gold, vectors, settings.title_cluster_threshold, auto, review_threshold, use_llm, model
        )
        semantic_rows.append(row)

    _row, merged, info = await _semantic_row(
        articles,
        gold,
        vectors,
        settings.title_cluster_threshold,
        settings.semantic_auto_threshold,
        review_threshold,
        use_llm,
        model,
    )
    predicted = predicted_pairs(merged)
    hard_negatives = {frozenset(pair) for pair in dataset.get("hard_negatives") or []}
    production = {
        "info": info,
        "metrics": prf(predicted, gold),
        "linked_pairs": [
            _describe_pair(pair, titles) for pair in sorted(gold & predicted, key=_pair_sort_key)
        ],
        "false_merges": [_describe_pair(pair, titles) for pair in sorted(hard_negatives & predicted, key=_pair_sort_key)],
        # FP is counted against every unlabelled pair, not just the labelled hard
        # negatives — so a report that lists only hard-negative hits can show FP 1 and
        # zero rows. Spell out the rest instead of leaving the number unexplained.
        "extra_merges": [
            _describe_pair(pair, titles)
            for pair in sorted(predicted - gold - hard_negatives, key=_pair_sort_key)
        ],
        "missed_links": [
            _describe_pair(pair, titles) for pair in sorted(gold - predicted, key=_pair_sort_key)
        ],
    }
    cross_run = (
        await evaluate_cross_run(
            articles,
            dataset,
            vectors,
            settings.title_cluster_threshold,
            settings.semantic_auto_threshold,
            review_threshold,
            use_llm,
            model,
        )
        if vectors
        else None
    )
    return {
        "title_rows": title_rows,
        "semantic_rows": semantic_rows,
        "production": production,
        "cross_run": cross_run,
    }


def _pair_sort_key(pair: frozenset[str]) -> tuple[str, str]:
    return tuple(sorted(pair))  # type: ignore[return-value]


def _describe_pair(pair: frozenset[str], titles: dict[str, str]) -> str:
    left, right = sorted(pair)
    return f"{titles.get(left, left)[:45]} ⇄ {titles.get(right, right)[:45]}"


# --- report -------------------------------------------------------------------


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def build_report(
    dataset: dict[str, Any],
    labels_meta: dict[str, Any],
    filter_rows: list[dict[str, Any]],
    misses: list[str],
    noise: list[str],
    clustering: dict[str, Any],
    vector_coverage: tuple[int, int, int],
    use_llm: bool,
    evidence: dict[str, Any] | None = None,
) -> str:
    settings = get_settings()
    stats = dataset.get("stats") or {}
    min_relevance = settings.min_relevance_score
    title_at = settings.title_cluster_threshold
    auto_at = settings.semantic_auto_threshold
    review_at = settings.semantic_review_threshold
    covered, total, embedded = vector_coverage

    lines: list[str] = ["# 过滤与聚类质量评测报告", ""]
    lines += [
        (
            f"- 数据集：`eval/dataset.yaml`（{stats.get('articles')} 篇：{stats.get('real')} 篇真实快照 + "
            f"{stats.get('constructed')} 篇构造跨源副本；标注为 {stats.get('relevant')} 相关 / "
            f"{stats.get('not_relevant')} 不相关）"
        ),
        (
            f"- 事件组：{stats.get('event_groups')} 组，其中 {stats.get('multi_member_groups')} 组为多成员；"
            f"必须合并的同类对 {stats.get('same_event_pairs')} 对，禁止合并的困难负例 "
            f"{stats.get('hard_negative_pairs')} 对"
        ),
        f"- 判定标准：{labels_meta.get('criteria') or '见 eval/labels.yaml 顶部注释'}（标注人：{labels_meta.get('labeler')}）",
        (
            f"- 生产配置：`MIN_RELEVANCE_SCORE={min_relevance}`、`TITLE_CLUSTER_THRESHOLD={title_at}`、"
            f"`SEMANTIC_AUTO_THRESHOLD={auto_at}`、`SEMANTIC_REVIEW_THRESHOLD={review_at}`"
        ),
        f"- 嵌入覆盖：{covered}/{total} 篇有向量"
        + ("（本次新算）" if embedded else "（全部命中缓存）" if covered == total else "（缺失会拉低语义召回）"),
        "",
    ]

    lines += ["## 1. 关键词过滤（是否值得跟踪）", ""]
    lines += ["以「人工判定应跟踪」为正类，`relevance_score >= 阈值` 为预测正类：", ""]
    lines += ["| 阈值 | 保留 | 精确率 | 召回率 | F1 | 误留 | 漏掉 |", "|---|---|---|---|---|---|---|"]
    for row in filter_rows:
        mark = " **（生产）**" if abs(row["threshold"] - min_relevance) < 1e-9 else ""
        lines.append(
            f"| {row['threshold']:.2f}{mark} | {row['kept']} | {_fmt(row['precision'])} | "
            f"{_fmt(row['recall'])} | {_fmt(row['f1'])} | {row['fp']} | {row['fn']} |"
        )
    lines += ["", f"生产阈值 {min_relevance} 处的具体错误：", ""]
    if misses:
        lines += [f"- 漏掉的相关文章（{len(misses)} 篇）："] + [f"  - {item}" for item in misses]
    else:
        lines.append("- 漏掉的相关文章：0 篇")
    if noise:
        lines += [f"- 误留的不相关文章（{len(noise)} 篇）："] + [f"  - {item}" for item in noise]
    else:
        lines.append("- 误留的不相关文章：0 篇")
    lines.append("")

    lines += ["## 2. 事件聚类 · 标题通道（阈值扫描）", ""]
    lines += [
        (
            "成对判定：同一事件组内的两篇文章必须落在同一簇（正类 = "
            f"{stats.get('same_event_pairs')} 对），其余全部为负类（含相邻版本困难负例）。"
        ),
        "",
        "| 标题阈值 | 精确率 | 召回率 | F1 | 误合并对 | 漏合并对 |",
        "|---|---|---|---|---|---|",
    ]
    for row in clustering["title_rows"]:
        mark = " **（生产）**" if abs(row["threshold"] - title_at) < 1e-9 else ""
        lines.append(
            f"| {row['threshold']:.2f}{mark} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | "
            f"{_fmt(row['f1'])} | {row['fp']} | {row['fn']} |"
        )
    lines += [
        "",
        (
            "读法：标题通道的误合并几乎全部来自**相邻版本 / 兄弟包**（标题只差版本号），"
            "调高阈值只能少合并几对，却会同时丢掉跨源改写副本的合并——不是同一个文本表面问题。"
        ),
        "",
    ]

    lines += ["## 3. 事件聚类 · 语义通道（自动阈值扫描）", ""]
    if not use_llm:
        lines += [
            (
                "下表只统计 `>= SEMANTIC_AUTO_THRESHOLD` 的自动链接；"
                f"`[{review_at}, auto)` 复核带按「不链接」计（保守下界）。加 `--llm` 会把复核带交给模型判定并计入。"
            ),
            "",
        ]
    else:
        lines += [
            f"下表含复核带 `[{review_at}, auto)` 的真实模型判定（本地 Qwen，每轮一次批量判定）。",
            "",
        ]
    if not covered:
        lines += ["（本轮没有可用向量，语义通道未测量）", ""]
    else:
        lines += [
            (
                "| 自动阈值 | 链接轮数 | 自动链接 | 首轮复核带 | 询问模型 | 模型判定链接 | 模型否决 | "
                "簇数 | 精确率 | 召回率 | F1 | 误合并对 | 漏合并对 |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in clustering["semantic_rows"]:
            mark = " **（生产）**" if abs(row["auto_threshold"] - auto_at) < 1e-9 else ""
            lines.append(
                f"| {row['auto_threshold']:.2f}{mark} | {row['rounds']} | {row['auto_linked']} | "
                f"{row['review_band_pairs']} | {row['reviewed_pairs']} | {row['model_linked']} | "
                f"{row['model_rejected']} | {row['clusters']} | "
                f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} | {row['fp']} | {row['fn']} |"
            )
        lines.append("")

    prod = clustering["production"]
    pm = prod["metrics"]
    lines += [
        "### 生产配置端到端",
        "",
        (
            f"- 标题 + 语义合并后：{prod['info']['clusters_after_merge']} 簇（语义链接 {prod['info'].get('rounds', 0)} 轮），"
            f"成对精确率 **{_fmt(pm['precision'])}**、召回率 **{_fmt(pm['recall'])}**、F1 **{_fmt(pm['f1'])}**"
            f"（TP {pm['tp']} / FP {pm['fp']} / FN {pm['fn']}）"
        ),
        "",
    ]
    if prod["false_merges"]:
        lines += [f"- 命中的困难负例（**不该合并却被合并**，{len(prod['false_merges'])} 对）："] + [
            f"  - {item}" for item in prod["false_merges"]
        ]
    else:
        lines.append("- 命中的困难负例：0 对")
    if prod.get("extra_merges"):
        lines += [
            (
                f"- 其它被合并但未标注的对（{len(prod['extra_merges'])} 对，即 FP 里除去困难负例的部分；"
                "要么是真误并，要么是标注缺了一条同事件对——两种都要人看一眼）："
            )
        ] + [f"  - {item}" for item in prod["extra_merges"]]
    if prod.get("linked_pairs"):
        lines += [f"- 已正确合并的同事件对（{len(prod['linked_pairs'])} 对）："] + [
            f"  - {item}" for item in prod["linked_pairs"]
        ]
    if prod["missed_links"]:
        lines += [f"- 漏掉的同事件对（{len(prod['missed_links'])} 对）："] + [f"  - {item}" for item in prod["missed_links"]]
    else:
        lines.append("- 漏掉的同事件对：0 对")
    lines.append("")

    cross = clustering.get("cross_run")
    lines += ["## 4. 跨运行事件接续（历史事件 → 当前运行）", ""]
    if not cross:
        lines += ["（本轮没有可用向量，或 `eval/dataset.yaml` 没有 `cross_run` 切分，故未测量）", ""]
    else:
        cm = cross["metrics"]
        lines += [
            (
                f"- 切分：历史 {cross['history_articles']} 篇 → {cross['history_events']} 个事件；"
                f"当前 {cross['current_articles']} 篇；跨侧必须合并对 {cm['tp'] + cm['fn']} 对"
            ),
            (
                f"- 跨侧成对精确率 **{_fmt(cm['precision'])}**、召回率 **{_fmt(cm['recall'])}**、"
                f"F1 **{_fmt(cm['f1'])}**（TP {cm['tp']} / FP {cm['fp']} / FN {cm['fn']}）"
            ),
            (
                f"- 历史链接观测：自动 {cross['info']['history_auto_linked']} 对，"
                f"模型复核后 {cross['info']['history_model_linked']} 对，"
                f"向量检索 {cross['info'].get('history_vector_index', 'json')}；"
                f"链接窗口放宽为 {cross['info'].get('thresholds', {}).get('link_days', '-')} 天"
                "（评测集是固定快照，EVENT_LINK_DAYS 时效窗口只属于生产策略，测的是链接质量本身）"
            ),
            "",
        ]
        if cross["false_merges"]:
            lines += [
                f"- 跨侧误合并（历史事件与当前文章不该合并却被合并，{len(cross['false_merges'])} 对）："
            ] + [f"  - {item}" for item in cross["false_merges"]]
        else:
            lines.append("- 跨侧误合并：0 对")
        if cross.get("extra_merges"):
            lines += [f"- 跨侧未标注却被合并的对（{len(cross['extra_merges'])} 对）："] + [
                f"  - {item}" for item in cross["extra_merges"]
            ]
        if cross["missed_links"]:
            lines += [f"- 跨侧漏合并（{len(cross['missed_links'])} 对）："] + [
                f"  - {item}" for item in cross["missed_links"]
            ]
        else:
            lines.append("- 跨侧漏合并：0 对")
        lines.append("")

    lines += ["## 5. 出处可信度分级（确定性规则）", ""]
    if not evidence or not evidence["labelled"]:
        lines += ["（`eval/labels.yaml` 没有 `evidence_tiers` 标注，故未测量）", ""]
    else:
        lines += [
            (
                f"- 标注文章：{evidence['labelled']} 篇（标注人：{labels_meta.get('evidence_labeler') or '未注明'}）；"
                f"规则准确率 **{_fmt(evidence['accuracy'])}**（{evidence['correct']}/{evidence['labelled']}）"
            ),
            f"- 判定标准：{labels_meta.get('evidence_criteria') or '见 eval/labels.yaml 顶部注释'}",
            (
                "- 读法：这是规则与人工标注的一致率，不是模型指标；错例通常意味着 "
                "`configs/publishers.yaml` 的名单需要补一条，或标注本身需要复核。"
            ),
            "",
            "| 期望 \\ 预测 | " + " | ".join(TIERS) + " |",
            "|---|" + "---|" * len(TIERS),
        ]
        for want in TIERS:
            cells = " | ".join(str(evidence["confusion"][want][got]) for got in TIERS)
            lines.append(f"| {want} | {cells} |")
        lines.append("")
        if evidence["errors"]:
            lines += [f"- 错例（{len(evidence['errors'])} 篇）："]
            for item in evidence["errors"]:
                lines.append(
                    f"  - 期望 {item['expected']} / 实际 {item['predicted']} ｜ {item['title'][:60]} ｜ "
                    f"{item['reason']} ｜ {item['url']}"
                )
        else:
            lines.append("- 错例：0 篇")
        lines.append("")
    return "\n".join(lines)


# --- main ---------------------------------------------------------------------


async def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = load_dataset(Path(args.dataset))
    articles, labels = split_dataset(dataset)
    settings = get_settings()

    config = load_source_config(Path(args.labels_config) if args.labels_config else settings.sources_path)
    filters = config.get("filters", {})
    include = [str(item) for item in filters.get("include_keywords", [])]
    exclude = [str(item) for item in filters.get("exclude_keywords", [])]

    filter_rows, scored = evaluate_filter(
        articles, labels, include, exclude, args.filter_grid or _filter_grid(settings.min_relevance_score)
    )
    misses, noise = filter_errors(scored, labels, settings.min_relevance_score)

    model = args.embedding_model if args.embedding_model is not None else (settings.embedding_model or "")
    vectors: dict[str, list[float]] = {}
    computed = 0
    if model and not args.no_embedding:
        cache_path = Path(args.vector_cache)
        try:
            vectors, computed = await vectors_for(articles, model, cache_path, allow_network=True)
        except Exception as exc:  # noqa: BLE001 - the title-pass numbers still stand without embeddings
            print(f"嵌入不可用，语义通道跳过：{type(exc).__name__}: {exc}")
    clustering = await evaluate_clustering(
        articles,
        dataset,
        vectors,
        args.title_grid or DEFAULT_TITLE_GRID,
        args.auto_grid or DEFAULT_AUTO_GRID,
        settings.semantic_review_threshold,
        args.llm,
        model,
    )
    evidence = evaluate_evidence(articles, labels)

    payload = {
        "dataset_stats": dataset.get("stats"),
        "config": {
            "min_relevance_score": settings.min_relevance_score,
            "title_cluster_threshold": settings.title_cluster_threshold,
            "semantic_auto_threshold": settings.semantic_auto_threshold,
            "semantic_review_threshold": settings.semantic_review_threshold,
            "embedding_model": model,
            "llm_verifier_included": args.llm,
        },
        "filter": {
            "rows": filter_rows,
            "dropped_but_relevant": misses,
            "kept_but_irrelevant": noise,
        },
        "clustering": clustering,
        "evidence": evidence,
        "vector_coverage": [len(vectors), len(articles), computed],
    }

    report = build_report(
        dataset,
        {
            "criteria": dataset.get("criteria"),
            "labeler": dataset.get("labeler"),
            "evidence_criteria": dataset.get("evidence_criteria"),
            "evidence_labeler": dataset.get("evidence_labeler"),
        },
        filter_rows,
        misses,
        noise,
        clustering,
        (len(vectors), len(articles), computed),
        args.llm,
        evidence=evidence,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    Path(str(out) + ".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
    print(f"报告已写入 {out}（原始数据 {out}.json）")
    return payload


def _filter_grid(current: float) -> list[float]:
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
    if current not in grid:
        grid.append(round(current, 2))
    return sorted(grid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "dataset.yaml"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "report.md"))
    parser.add_argument("--labels-config", default=None, help="filters to score against; default configs/sources.yaml")
    parser.add_argument("--vector-cache", default=str(ROOT / "eval" / ".vector_cache.json"))
    parser.add_argument("--embedding-model", default=None, help="default: EMBEDDING_MODEL setting")
    parser.add_argument("--no-embedding", action="store_true", help="skip the semantic pass entirely")
    parser.add_argument("--llm", action="store_true", help="also send the review band to the chat model")
    parser.add_argument("--title-grid", default=None, help="comma separated title thresholds")
    parser.add_argument("--auto-grid", default=None, help="comma separated semantic auto thresholds")
    parser.add_argument("--filter-grid", default=None, help="comma separated relevance thresholds")
    args = parser.parse_args()
    for name in ("title_grid", "auto_grid", "filter_grid"):
        raw = getattr(args, name)
        setattr(args, name, [float(item) for item in raw.split(",")] if raw else None)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
