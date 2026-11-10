from types import SimpleNamespace

from app.graph.nodes import (
    _extract_llm_usage,
    _merge_llm_metrics,
    _new_llm_metrics,
    _record_llm_call,
    _record_llm_failure,
)


def test_extract_usage_prefers_langchain_usage_metadata():
    response = SimpleNamespace(
        usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        response_metadata={},
    )
    assert _extract_llm_usage(response) == {"input": 120, "output": 45, "total": 165}


def test_extract_usage_falls_back_to_raw_token_usage():
    response = SimpleNamespace(
        usage_metadata=None,
        response_metadata={"token_usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100}},
    )
    assert _extract_llm_usage(response) == {"input": 80, "output": 20, "total": 100}


def test_extract_usage_returns_none_when_endpoint_reports_nothing():
    response = SimpleNamespace(usage_metadata=None, response_metadata={})
    assert _extract_llm_usage(response) is None


def test_record_call_and_failure_aggregate_by_purpose():
    metrics = _new_llm_metrics()
    _record_llm_call(metrics, "article_analysis", 1.2, {"input": 100, "output": 50, "total": 150})
    _record_llm_call(metrics, "article_analysis", 2.0, None)  # endpoint without usage reporting
    _record_llm_call(metrics, "brief_commentary", 3.0, {"input": 300, "output": 100, "total": 400})
    _record_llm_failure(metrics, "article_analysis", 0.5)

    assert metrics["calls"] == 4
    assert metrics["failures"] == 1
    assert metrics["usage_reported"] == 2
    assert metrics["prompt_tokens"] == 400
    assert metrics["completion_tokens"] == 150
    assert metrics["total_tokens"] == 550
    assert metrics["latency_seconds_total"] == 6.7
    assert metrics["latency_seconds_max"] == 3.0
    assert metrics["by_purpose"]["article_analysis"] == {
        "calls": 3,
        "failures": 1,
        "total_tokens": 150,
        "latency_seconds_total": 3.7,
    }
    assert metrics["by_purpose"]["brief_commentary"]["total_tokens"] == 400


def test_merge_llm_metrics_combines_two_runs_of_bookkeeping():
    target = _new_llm_metrics()
    _record_llm_call(target, "article_analysis", 1.0, {"input": 10, "output": 5, "total": 15})
    source = _new_llm_metrics()
    _record_llm_call(source, "brief_commentary", 2.5, {"input": 20, "output": 8, "total": 28})
    _record_llm_failure(source, "brief_commentary", 0.3)

    merged = _merge_llm_metrics(target, source)
    assert merged["calls"] == 3
    assert merged["failures"] == 1
    assert merged["total_tokens"] == 43
    assert merged["latency_seconds_total"] == 3.8
    assert merged["latency_seconds_max"] == 2.5
    assert set(merged["by_purpose"]) == {"article_analysis", "brief_commentary"}
    assert merged["by_purpose"]["brief_commentary"]["failures"] == 1
