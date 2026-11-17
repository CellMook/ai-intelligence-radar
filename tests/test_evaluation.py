"""Tests for the evaluation harness (scripts/evaluate.py) and the shipped dataset.

The metric maths and the sweep plumbing are checked on tiny synthetic datasets so a wrong
precision/recall cannot slip into the committed report; the real eval/dataset.yaml is checked
for structural consistency (unique ids, groups that reference real articles, ...).
"""

import json
import sys
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate  # scripts/ is on sys.path (set above)


def _row(article_id: str, title: str, domain: str) -> dict:
    return {
        "id": article_id,
        "title": title,
        "url": f"https://{domain}/{article_id}",
        "source_id": f"rss:{domain}",
        "source_name": domain,
        "publisher_domain": domain,
        "category": "research",
        "published_at": None,
        "content": f"{title} body text about agents",
        "summary": "",
        "relevance": True,
        "group": None,
        "origin": "real",
    }


TINY_DATASET = {
    "articles": [
        _row("a1", "Alpha model release", "one.example.com"),
        _row("a2", "Alpha model: what changed", "two.example.com"),
        _row("a3", "Team ships the Alpha model", "three.example.com"),
        _row("a4", "Gamma benchmark paper", "four.example.com"),
    ],
    "groups": {"alpha-launch": ["a1", "a2", "a3"]},
    "hard_negatives": [["a1", "a4"], ["a2", "a4"], ["a3", "a4"]],
    "stats": {"same_event_pairs": 3, "hard_negative_pairs": 3},
}

TINY_VECTORS = {
    "a1": [1.0, 0.0, 0.0],
    "a2": [1.0, 0.0, 0.0],
    "a3": [1.0, 0.0, 0.0],
    "a4": [0.0, 1.0, 0.0],
}


# ---------------------------------------------------------------- metric maths ---


def test_prf_counts_pairs_and_derives_f1():
    gold = {frozenset(("a", "b")), frozenset(("a", "c")), frozenset(("b", "c"))}
    predicted = {frozenset(("a", "b")), frozenset(("a", "d"))}
    metrics = evaluate.prf(predicted, gold)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 2)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(2 * 0.5 * (1 / 3) / (0.5 + 1 / 3))


def test_prf_defines_zero_when_a_side_is_empty():
    assert evaluate.prf(set(), set())["f1"] == 0.0
    assert evaluate.prf({frozenset(("a", "b"))}, set())["recall"] == 0.0
    perfect = evaluate.prf({frozenset(("a", "b"))}, {frozenset(("a", "b"))})
    assert (perfect["precision"], perfect["recall"], perfect["f1"]) == (1.0, 1.0, 1.0)


def test_gold_and_predicted_pairs_use_the_same_representation():
    gold = evaluate.gold_pairs(TINY_DATASET)
    assert gold == {frozenset(("a1", "a2")), frozenset(("a1", "a3")), frozenset(("a2", "a3"))}
    articles, _labels = evaluate.split_dataset(TINY_DATASET)
    merged = [[article for article in articles if article.id in {"a1", "a2"}], [articles[3]]]
    assert evaluate.predicted_pairs(merged) == {frozenset(("a1", "a2"))}


def test_title_pass_does_not_link_the_tiny_cross_source_group():
    """The synthetic group must be title-apart, otherwise the semantic sweep measures nothing."""
    articles, _labels = evaluate.split_dataset(TINY_DATASET)
    clusters = evaluate._title_clusters(articles, 0.78)
    assert len(clusters) == 4


# ------------------------------------------------------------------ filter pass ---


def test_evaluate_filter_sweeps_thresholds_and_reports_errors():
    dataset = {
        **TINY_DATASET,
        "articles": [
            _row("a1", "New LangGraph agent release", "one.example.com"),
            _row("a2", "Neurosurgery prediction model review", "two.example.com"),
        ],
    }
    dataset["articles"][1]["relevance"] = False
    articles, labels = evaluate.split_dataset(dataset)
    rows, scored = evaluate.evaluate_filter(articles, labels, ["langgraph", "agent"], ["casino"], [0.0, 0.5])

    at_zero = next(row for row in rows if row["threshold"] == 0.0)
    assert (at_zero["kept"], at_zero["tp"], at_zero["fp"], at_zero["recall"]) == (2, 1, 1, 1.0)
    at_half = next(row for row in rows if row["threshold"] == 0.5)
    assert at_half["kept"] == 1 and at_half["fp"] == 0

    misses, noise = evaluate.filter_errors(scored, labels, 0.0)
    assert not misses
    assert len(noise) == 1 and "Neurosurgery" in noise[0]


# ------------------------------------------------------------ clustering sweeps ---


async def test_semantic_sweep_links_the_group_and_scores_it_perfect():
    articles, _labels = evaluate.split_dataset(TINY_DATASET)
    result = await evaluate.evaluate_clustering(
        articles, TINY_DATASET, TINY_VECTORS, [0.78], [0.9], 0.5, use_llm=False, model="fake-embed"
    )
    row = result["semantic_rows"][0]
    assert row["clusters"] == 2 and row["auto_linked"] == 2
    metrics = result["production"]["metrics"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (3, 0, 0)
    assert (metrics["precision"], metrics["recall"], metrics["f1"]) == (1.0, 1.0, 1.0)
    assert result["production"]["false_merges"] == [] and result["production"]["missed_links"] == []


async def test_semantic_sweep_names_a_false_merge():
    """A hard negative that gets merged must show up by name, not only as a count."""
    vectors = {**TINY_VECTORS, "a4": [1.0, 0.0, 0.0]}  # now the outlier looks identical
    articles, _labels = evaluate.split_dataset(TINY_DATASET)
    result = await evaluate.evaluate_clustering(
        articles, TINY_DATASET, vectors, [0.78], [0.9], 0.5, use_llm=False, model="fake-embed"
    )
    production = result["production"]
    assert production["metrics"]["fp"] >= 1
    assert any("Gamma benchmark" in item for item in production["false_merges"])


async def test_cross_run_measurement_links_current_articles_to_stored_history():
    dataset = {
        **TINY_DATASET,
        "cross_run": {"history": ["a1"], "current": ["a2", "a3"]},
    }
    articles, _labels = evaluate.split_dataset(dataset)
    result = await evaluate.evaluate_cross_run(
        articles, dataset, TINY_VECTORS, 0.78, 0.9, 0.5, use_llm=False, model="fake-embed"
    )

    assert result is not None
    assert result["history_articles"] == 1 and result["current_articles"] == 2
    assert result["history_events"] == 1
    assert result["info"]["thresholds"]["link_days"] == 3650  # frozen snapshot: window policy must not slide
    metrics = result["metrics"]
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (2, 0, 0)
    assert result["false_merges"] == [] and result["missed_links"] == []


async def test_report_contains_the_three_measurement_sections():
    articles, _labels = evaluate.split_dataset(TINY_DATASET)
    clustering = await evaluate.evaluate_clustering(
        articles, TINY_DATASET, TINY_VECTORS, [0.78], [0.9], 0.5, use_llm=False, model="fake-embed"
    )
    report = evaluate.build_report(
        TINY_DATASET,
        {"criteria": "测试标准", "labeler": "test"},
        [{"threshold": 0.2, "kept": 2, "tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "recall": 1.0, "f1": 2 / 3}],
        ["one.example.com ｜ Alpha model release ｜ 得分 0.25"],
        [],
        clustering,
        (4, 4, 0),
        use_llm=False,
    )
    for heading in ("## 1. 关键词过滤", "## 2. 事件聚类 · 标题通道", "## 3. 事件聚类 · 语义通道", "## 4. 跨运行事件接续"):
        assert heading in report
    assert "漏掉的相关文章（1 篇）" in report
    assert "命中的困难负例：0 对" in report


# ---------------------------------------------------------------- real dataset ---


@pytest.fixture()
def shipped_dataset() -> dict:
    return yaml.safe_load((ROOT / "eval" / "dataset.yaml").read_text(encoding="utf-8"))


def test_shipped_dataset_is_structurally_valid(shipped_dataset: dict):
    articles = shipped_dataset["articles"]
    ids = [article["id"] for article in articles]
    assert len(ids) == len(set(ids))

    by_id = {article["id"]: article for article in articles}
    groups = shipped_dataset["groups"]
    assert groups, "评测集必须包含同事件组，否则召回率无法测量"
    for key, members in groups.items():
        assert len(members) >= 2
        assert all(member in by_id for member in members), key
        for member in members:
            assert by_id[member]["group"] == key

    gold = evaluate.gold_pairs(shipped_dataset)
    for pair in shipped_dataset["hard_negatives"]:
        assert pair[0] in by_id and pair[1] in by_id
        assert frozenset(pair) not in gold, f"{pair} 既是困难负例又在同一个事件组里"


def test_shipped_dataset_stats_match_its_content(shipped_dataset: dict):
    stats = shipped_dataset["stats"]
    articles = shipped_dataset["articles"]
    assert stats["articles"] == len(articles)
    assert stats["relevant"] + stats["not_relevant"] == len(articles)
    assert stats["real"] + stats["constructed"] == len(articles)
    assert stats["not_relevant"] == sum(1 for article in articles if not article["relevance"])
    assert stats["event_groups"] == len(shipped_dataset["groups"])
    assert stats["same_event_pairs"] == len(evaluate.gold_pairs(shipped_dataset))
    assert stats["hard_negative_pairs"] == len(shipped_dataset["hard_negatives"])
    # Recall needs same-event evidence: constructed copies plus the real duplicate groups
    # the second run added. A group made only of constructed copies must have an original.
    by_id = {article["id"]: article for article in articles}
    constructed_groups = {
        key
        for key, members in shipped_dataset["groups"].items()
        if any(by_id[member]["origin"] == "constructed" for member in members)
    }
    real_duplicate_groups = {
        key
        for key, members in shipped_dataset["groups"].items()
        if all(by_id[member]["origin"] == "real" for member in members)
    }
    assert stats["constructed"] >= len(constructed_groups)
    assert real_duplicate_groups, "第二次运行应至少提供一组真实跨链路重复"


def test_shipped_dataset_has_a_cross_run_split(shipped_dataset: dict):
    by_id = {article["id"] for article in shipped_dataset["articles"]}
    cross = shipped_dataset["cross_run"]
    history = set(cross["history"])
    current = set(cross["current"])
    assert history and current
    assert not history & current
    assert history <= by_id and current <= by_id

    cross_pairs = {
        frozenset(pair)
        for members in shipped_dataset["groups"].values()
        for pair in combinations(members, 2)
        if evaluate._one_in_each(pair[0], pair[1], history, current)
    }
    stats = shipped_dataset["stats"]
    assert stats["cross_run_history"] == len(history)
    assert stats["cross_run_current"] == len(current)
    assert stats["cross_run_same_event_pairs"] == len(cross_pairs)


def test_constructed_copies_are_labelled_and_use_fixture_domains(shipped_dataset: dict):
    constructed = [article for article in shipped_dataset["articles"] if article["origin"] == "constructed"]
    assert constructed
    for article in constructed:
        assert article["group"], "构造副本必须属于某个同事件组，否则它只是噪声"
        assert article["publisher_domain"].endswith((".example.net", ".example.cn"))
        assert ".example." in article["url"]  # never a reachable URL

    titles = {article["title"] for article in constructed}
    assert len(titles) == len(constructed)  # each copy is a rewrite, not a title duplicate


# ---------------------------------------------------------------- evidence tiers ---


def test_evidence_metrics_score_only_labelled_articles(tmp_path):
    """Unlabelled articles are neither right nor wrong; the matrix keeps every tier
    row so a missing label class stays visible instead of vanishing from the table."""
    dataset = {
        "articles": [
            {
                **_row("e-official", "Official release note", "openai.com"),
                "evidence_tier_expected": "primary",
            },
            {
                # Deliberately wrong label: the shipped policy reads openai.com as
                # first-party, so this row must land in the confusion matrix's
                # (social -> primary) cell and in errors, not in the accuracy count.
                **_row("e-mislabelled", "Another official note", "openai.com"),
                "evidence_tier_expected": "social",
            },
            {**_row("e-unlabelled", "Some other story", "example.org")},
        ]
    }
    articles, labels = evaluate.split_dataset(dataset)

    result = evaluate.evaluate_evidence(articles, labels)
    assert result["labelled"] == 2  # the unlabelled row is not scored at all
    assert result["correct"] == 1
    assert result["accuracy"] == 0.5
    assert result["confusion"]["primary"]["primary"] == 1
    assert result["confusion"]["social"]["primary"] == 1  # the mislabel shows up as a cell
    assert result["confusion"]["unknown"] == dict.fromkeys(result["confusion"]["primary"], 0)
    assert [item["id"] for item in result["errors"]] == ["e-mislabelled"]
    error = result["errors"][0]
    assert (error["expected"], error["predicted"]) == ("social", "primary")
    assert error["reason"]


def test_shipped_dataset_labels_every_evidence_class(shipped_dataset: dict):
    stats = shipped_dataset["stats"]
    labelled = [item for item in shipped_dataset["articles"] if item.get("evidence_tier_expected")]
    assert stats["evidence_labelled"] == len(labelled) > 0
    assert {item["evidence_tier_expected"] for item in labelled} <= {
        "primary",
        "authoritative",
        "social",
        "aggregator",
        "unknown",
    }
    # A tier label must sit on an article the dataset actually keeps, or the report
    # would silently score nothing.
    ids = {item["id"] for item in shipped_dataset["articles"]}
    assert all(item["evidence_tier_expected"] and item["id"] in ids for item in labelled)


def test_shipped_evidence_labels_agree_with_the_shipped_policy(shipped_dataset: dict):
    """The tier rules and the domain lists are edited separately, and that is exactly
    where they drift apart: a label that the current policy no longer reproduces is a
    bug in one of them, not a score to average out."""
    articles, labels = evaluate.split_dataset(deepcopy(shipped_dataset))

    result = evaluate.evaluate_evidence(articles, labels)
    mistakes = [
        f"{item['id']} {item['title'][:40]}: 期望 {item['expected']}，判成 {item['predicted']}（{item['reason']}）"
        for item in result["errors"]
    ]
    assert not mistakes, "出处分级与标注不一致：\n" + "\n".join(mistakes)


def test_committed_report_accounts_for_every_false_positive():
    """The report used to print "FP 1" while listing zero merges, because only labelled
    hard negatives were itemised. FP must always be fully itemised, in the JSON the
    dashboard reads as well as in the markdown."""
    report = json.loads((ROOT / "eval" / "report.md.json").read_text(encoding="utf-8"))

    for name, block in (
        ("production", report["clustering"]["production"]),
        ("cross_run", report["clustering"]["cross_run"]),
    ):
        metrics = block["metrics"]
        listed = len(block["false_merges"]) + len(block["extra_merges"])
        assert metrics["fp"] == listed, f"{name}: FP {metrics['fp']} 但只列了 {listed} 对"

    evidence = report["evidence"]
    assert evidence["labelled"] > 0
    assert evidence["accuracy"] == evidence["correct"] / evidence["labelled"]
    assert sum(sum(row.values()) for row in evidence["confusion"].values()) == evidence["labelled"]
    assert len(evidence["errors"]) == evidence["labelled"] - evidence["correct"]
