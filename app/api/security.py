"""Token authentication and cross-site request guards for the API.

There are no user accounts here: bearer tokens are the right size for a local-first
deployment. Since `USERS_CONFIG` there can be more than one token, each with a role:

* `API_TOKEN` is the operator token (role `admin`), and so are user entries declared
  with `role: admin` in users.yaml;
* `role: viewer` tokens may read everything but perform no mutation.

Three independent rules matter:

1. When any token is configured (operator or per-user), every `/api/v1` endpoint except
   `/api/v1/health` requires one. Health stays readable so a monitoring probe can check
   the process without a secret.
2. Mutating requests must be same-site. This runs **even with no token configured**, because
   a page opened on any machine in the same LAN can otherwise POST to the radar: the browser
   hides the response, not the request. Triggering a run burns local inference, so this is
   not a theoretical concern on a shared network.
3. Mutating requests additionally require an `admin`-role token: a viewer token answers
   reads, never model spend, approvals or health resets.

`/docs` and `/openapi.json` stay open on purpose (they describe the API, not its data); with
a token configured, use the Authorize button there or send the header with curl.
"""

import hmac
from typing import Any
from urllib.parse import urlsplit

from app.users import ApiUser, find_user

API_PREFIX = "/api/"  # everything under /api is judged, so a future version prefix inherits the guard
PUBLIC_PATHS = frozenset({"/api/v1/health"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
TOKEN_HEADER = "x-api-token"

# (name, role) for the request's principal; "operator" is the API_TOKEN holder.
Principal = tuple[str, str]


def extract_token(headers: dict[str, str] | Any) -> str | None:
    """Bearer header first, then the X-API-Token header the dashboard uses."""
    authorization = str(headers.get("authorization") or "")
    scheme, _, value = authorization.partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip()
    supplied = str(headers.get(TOKEN_HEADER) or "").strip()
    return supplied or None


def token_matches(supplied: str | None, configured: str) -> bool:
    if not supplied:
        return False
    return hmac.compare_digest(supplied, configured)


def authenticate(
    headers: dict[str, str] | Any, configured_token: str, users: tuple[ApiUser, ...]
) -> Principal | None:
    """Resolve the request's principal from its token, or None when unrecognized."""
    token = extract_token(headers)
    if configured_token and token_matches(token, configured_token):
        return ("operator", "admin")
    user = find_user(token, users)
    if user is not None:
        return (user.name, user.role)
    return None


def _host(value: str) -> str:
    """Host plus explicit port from an Origin/Referer value or a request URL."""
    parts = urlsplit(value)
    if not parts.netloc:
        return value.strip().lower()  # bare host:port
    host = parts.hostname or ""
    return f"{host}:{parts.port}" if parts.port else host.lower()


def is_same_site(headers: dict[str, str] | Any, request_url: str) -> bool:
    """True when the request looks same-site, or comes from a non-browser client.

    A reverse proxy must forward the original Host (or X-Forwarded-Host); otherwise an
    https Origin compared against an internal http host would be rejected.
    """
    site = str(headers.get("sec-fetch-site") or "").lower()
    if site == "cross-site":
        return False
    if site in {"same-origin", "same-site"}:
        return True

    request_host = _host(request_url)
    forwarded_host = str(headers.get("x-forwarded-host") or "").strip()
    allowed = {request_host, *([_host(forwarded_host)] if forwarded_host else [])}
    for header in ("origin", "referer"):
        value = str(headers.get(header) or "").strip()
        if value:
            return _host(value) in allowed
    return True  # no browser markers at all: curl, scripts, health probes


def check_request(
    path: str,
    method: str,
    headers: dict[str, str] | Any,
    request_url: str,
    configured_token: str,
    users: tuple[ApiUser, ...] = (),
) -> tuple[int, str] | None:
    """Return (status, detail) to answer with instead of the request, or None to allow it.

    Fail-closed by construction: anything under API_PREFIX is judged, only PUBLIC_PATHS
    are exempted, the CSRF rule applies to every unsafe method regardless of the token,
    and unsafe methods additionally need an admin-role principal.
    """
    if not path.startswith(API_PREFIX) or method.upper() == "OPTIONS":
        return None
    if path in PUBLIC_PATHS:
        return None
    token_required = bool(configured_token) or bool(users)
    if token_required:
        principal = authenticate(headers, configured_token, users)
        if principal is None:
            return 401, "Missing or invalid token: set API_TOKEN and send it as Authorization: Bearer <token>"
    else:
        principal = ("anonymous", "admin")  # open mode (loopback default)
    if method.upper() not in SAFE_METHODS:
        if not is_same_site(headers, request_url):
            return 403, "Cross-site write refused: this API has no CSRF token, so browsers must be same-origin"
        if principal[1] != "admin":
            return 403, f"Read-only token: {principal[0]} (viewer) cannot mutate; use the operator token"
    return None
