import base64
import hashlib

import httpx
import pytest

from app.sources.reddit import OAUTH_API_ROOT, OAUTH_TOKEN_URL, RedditSource

LISTING_PAYLOAD = {
    "data": {
        "children": [
            {
                "data": {
                    "id": "post-1",
                    "title": "New local model release",
                    "permalink": "/r/LocalLLaMA/comments/post-1/release/",
                    "url": "https://example.com/model",
                    "created_utc": 1_700_000_000,
                    "author": "researcher",
                    "score": 42,
                    "num_comments": 7,
                    "link_flair_text": "New Model",
                }
            }
        ]
    }
}


def _patch_transport(monkeypatch, handler) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(recording_handler)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)
    return requests


def _source(**kwargs) -> RedditSource:
    return RedditSource(
        "LocalLLaMA",
        limit=15,
        client_id="client-id",
        client_secret="client-secret",
        user_agent="linux:ai-intelligence-radar:test",
        source_id="reddit_localllama",
        **kwargs,
    )


async def test_oauth_token_is_reused_for_listing_requests(monkeypatch):
    requests = _patch_transport(
        monkeypatch,
        lambda request: (
            httpx.Response(200, json={"access_token": "token-1", "expires_in": 3600})
            if request.method == "POST"
            else httpx.Response(200, json=LISTING_PAYLOAD)
        ),
    )
    source = _source()

    first = await source.fetch()
    second = await source.fetch()

    token_requests = [request for request in requests if request.method == "POST"]
    listing_requests = [request for request in requests if request.method == "GET"]
    assert len(token_requests) == 1
    assert len(listing_requests) == 2
    assert str(token_requests[0].url) == OAUTH_TOKEN_URL
    expected_basic = base64.b64encode(b"client-id:client-secret").decode()
    assert token_requests[0].headers["authorization"] == f"Basic {expected_basic}"
    assert str(listing_requests[0].url).startswith(f"{OAUTH_API_ROOT}/r/LocalLLaMA/hot")
    assert listing_requests[0].headers["authorization"] == "Bearer token-1"
    assert first[0].source_id == "reddit_localllama"
    assert first[0].id == hashlib.sha256(b"reddit_localllama:t3_post-1").hexdigest()[:20]
    assert first[0].metadata["score"] == 42
    assert second[0].id == first[0].id


async def test_oauth_401_invalidates_token_and_retries_once(monkeypatch):
    token_number = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_number
        if request.method == "POST":
            token_number += 1
            return httpx.Response(
                200, json={"access_token": f"token-{token_number}", "expires_in": 3600}
            )
        if request.headers["authorization"] == "Bearer token-1":
            return httpx.Response(401)
        return httpx.Response(200, json=LISTING_PAYLOAD)

    requests = _patch_transport(monkeypatch, handler)
    articles = await _source().fetch()

    assert len(articles) == 1
    assert len([request for request in requests if request.method == "POST"]) == 2
    assert [
        request.headers["authorization"] for request in requests if request.method == "GET"
    ] == [
        "Bearer token-1",
        "Bearer token-2",
    ]


def test_oauth_requires_both_credentials():
    with pytest.raises(ValueError, match="both client ID and client secret"):
        RedditSource("LocalLLaMA", client_id="client-id")

