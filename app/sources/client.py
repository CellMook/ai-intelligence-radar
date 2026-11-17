"""One place where every network source builds its httpx client.

Kept separate on purpose: a deployment that needs a proxy to reach overseas
feeds sets **one** setting (``FETCH_PROXY``, an ``http://``, ``https://`` or
``socks5://`` URL pointing at a local proxy client — v2ray/Xray, Clash, and
similar all expose one), and every source inherits it. Routing which host goes
direct and which goes through the proxy is the proxy client's job (its rules
mode); the radar just hands it the traffic.

The proxy is deliberately **not** applied to the LLM and embedding clients
(``app/llm.py`` / ``app/embeddings.py``): those point at a local model server,
and sending localhost through an overseas proxy would only break them.
"""

import httpx

from app.config import get_settings


def fetch_proxy_configured() -> bool:
    """True when source traffic is routed through a proxy: hostname resolution
    then happens at the proxy exit, so local DNS results prove nothing (see
    app/security.py)."""
    return bool((get_settings().fetch_proxy or "").strip())


def source_client_kwargs(*, timeout: float, follow_redirects: bool = False) -> dict:
    kwargs: dict = {"timeout": timeout, "follow_redirects": follow_redirects}
    proxy = (get_settings().fetch_proxy or "").strip()
    if proxy:
        kwargs["proxy"] = proxy
    return kwargs


def source_client(*, timeout: float, follow_redirects: bool = False) -> httpx.AsyncClient:
    return httpx.AsyncClient(**source_client_kwargs(timeout=timeout, follow_redirects=follow_redirects))
