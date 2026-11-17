"""URL safety checks for outbound fetches.

v0.1 scope: scheme allow-list plus public-address validation. The collect node
checks each configured feed URL before fetching, and the RSS transport calls this
for every redirect hop. Other source adapters still let httpx follow redirects, so
keep SSRF_GUARD on.

When ``FETCH_PROXY`` is set the traffic is resolved and dialled at the proxy exit,
so resolving the hostname *locally* to validate it is not just useless but wrong:
local DNS can be poisoned (e.g. reddit.com answering a fake IPv6 on some networks)
and would block feeds the proxy reaches fine. Callers then pass ``resolve_dns=False``:
the scheme/host checks stay, and a **literal** IP host is still validated, but a
hostname is handed to the proxy whose rules decide where it lands. That trust
boundary is the documented meaning of "routing is the proxy client's job".
"""

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse


class UnsafeURL(ValueError):
    """Raised when a URL must not be fetched by this application."""


async def ensure_public_http_url(url: str, *, resolve_dns: bool = True) -> None:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURL(f"scheme not allowed: {parsed.scheme or '<none>'}")
    host = parsed.hostname
    if not host:
        raise UnsafeURL("URL has no host")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not literal.is_global:
            raise UnsafeURL(f"{host} is a non-public address")
        return
    if not resolve_dns:
        return  # hostname resolution happens at the proxy exit; local DNS is not authoritative
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port)
    except (socket.gaierror, UnicodeError) as exc:
        raise UnsafeURL(f"DNS resolution failed for {host}: {exc}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise UnsafeURL(f"{host} resolves to non-public address {address}")
