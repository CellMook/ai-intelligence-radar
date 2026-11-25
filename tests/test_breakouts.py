from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.breakouts import current_breakouts, refresh_breakouts
from app.models import Article
from app.storage.database import Database

NOW = datetime(2026, 11, 25, 9, tzinfo=UTC)
REINSTATEMENT = "https://nvidianews.nvidia.com/news/nvidia-board-reinstates-jensen-huang"
CNBC = "https://www.cnbc.com/2026/11/23/nvidia-jensen-huang-ceo.html"
EXECUTIVE = "Jensen Huang"


def article(id, title, url, *, source="feed", hours=48, event_id=None, reasons=None, thread=None, points=0):
    return Article(
        id=id, title=title, url=url, source_id=source, source_name=source,
        event_id=event_id, published_at=NOW - timedelta(hours=hours), reasons=reasons or [],
        metadata={"hn_object_id": thread, "points": points, "num_comments": points // 2},
    )


@pytest.mark.asyncio
async def test_reinstatement_followup_merges_original_report_and_discussions(tmp_path, monkeypatch):
    db = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    db.initialize()
    official = article(
        "official", f"NVIDIA Board Reinstates {EXECUTIVE} as President, CEO and Board Director",
        REINSTATEMENT, source="nvidia_newsroom", event_id="nvidia-event",
        reasons=["official_executive_change"],
    )
    official.title_zh = "英伟达董事会宣布 CEO 复任"
    hot = article(
        "hot", f"{EXECUTIVE} reinstated as CEO", CNBC, source="hackernews:hot:nvidia",
        event_id="nvidia-event", reasons=["high_engagement_hn"], thread="50611576", points=2800,
    )
    hot.content = f"Submitter context with a link to the press release {REINSTATEMENT}."
    duplicate = hot.model_copy(update={"url": CNBC + "?utm_source=hn", "metadata": {**hot.metadata, "points": 2817}})
    official_thread = article(
        "thread", official.title, official.url, source="hackernews:nvidia", thread="50611588", points=12,
    )
    earlier_news = article(
        "departure", f"{EXECUTIVE} resigns as Nvidia CEO", "https://www.reuters.com/nvidia-departure",
        source="hackernews:nvidia", thread="50610000", hours=47, points=3000, event_id="nvidia-event",
    )
    copy = article(
        "copy", official.title, "https://www.reuters.com/news/nvidia-reinstatement",
        source="hackernews:nvidia", thread="50611589",
    )
    db.save_results([a.model_dump(mode="json") for a in (official, hot)], [], "run", NOW.isoformat(), {}, [])

    queries = []

    async def follow_up(source, *, window):
        queries.append(source.query)
        assert window[0] == NOW - timedelta(hours=72)
        assert window[1] == NOW - timedelta(hours=12)
        return [duplicate, official_thread, earlier_news, copy]

    monkeypatch.setattr("app.breakouts.HackerNewsSource.fetch", follow_up)
    stats = await refresh_breakouts(db, NOW.isoformat(), now=NOW)
    assert queries == ["nvidia jensen huang"]
    assert stats == {"items": 1, "followups_searched": 1, "followups_failed": 0}
    (card,) = current_breakouts(db, now=NOW)["items"]
    assert card["status"] == "official"
    assert card["title"] == official.title_zh
    assert card["event_id"] == "nvidia-event"
    assert card["points"] == 2817
    assert [link["url"] for link in card["sources"]["official"]] == [REINSTATEMENT]
    assert [link["url"] for link in card["sources"]["reporting"]] == [CNBC]
    assert [link["url"].split("=")[-1] for link in card["sources"]["community"]] == ["50611576", "50611588", "50611589"]
    assert current_breakouts(db, now=NOW + timedelta(hours=25))["items"] == []

    async def unavailable(*args, **kwargs):
        raise httpx.ConnectError("unavailable")

    monkeypatch.setattr("app.breakouts.HackerNewsSource.fetch", unavailable)
    stats = await refresh_breakouts(db, NOW.isoformat(), now=NOW)
    assert stats["followups_failed"] == 1
    assert current_breakouts(db, now=NOW)["items"][0]["follow_up"] == "failed"


@pytest.mark.asyncio
async def test_heat_can_trigger_search_without_confirming_claim_and_cards_are_capped(tmp_path, monkeypatch):
    db = Database(f"sqlite:///{tmp_path / 'radar.db'}")
    db.initialize()
    hot = [
        article(str(i), f"{project} introduces local streaming", f"https://example.org/{project}",
                source="hackernews:hot:ai", reasons=["high_engagement_hn"], thread=str(20000 + i), points=i * 200)
        for i, project in enumerate(("Falcon", "Sparrow", "Lark", "Wren"), start=1)
    ]
    direct_link = article(
        "link", hot[-1].title, "https://www.cnbc.com/wren.html",
        source="hackernews:project", thread="38656542",
    )

    async def follow_up(source, *, window):
        return [direct_link] if "wren" in source.query else []

    monkeypatch.setattr("app.breakouts.HackerNewsSource.fetch", follow_up)
    db.save_results([a.model_dump(mode="json") for a in hot], [], "run", NOW.isoformat(), {}, [])
    await refresh_breakouts(db, NOW.isoformat(), now=NOW)
    snapshot = current_breakouts(db, now=NOW)
    assert [card["id"] for card in snapshot["items"]] == ["4", "3", "2"]
    assert all(card["status"] == "unverified" for card in snapshot["items"])
    assert snapshot["items"][0]["sources"]["reporting"][0]["url"] == direct_link.url
    db.save_breakouts((NOW - timedelta(minutes=1)).isoformat(), NOW.isoformat(), [])
    assert current_breakouts(db, now=NOW) == snapshot
