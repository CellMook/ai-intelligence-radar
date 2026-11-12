"""Per-user API tokens so a colleague's dashboard need not carry operator authority.

`API_TOKEN` stays the operator token and is never replaced by this file. ``users.yaml``
adds named tokens underneath it::

    users:
      - name: "chen"
        token: "long-random-string"
        role: viewer    # viewer: GET only; admin: same authority as API_TOKEN

A missing file simply means "no per-user tokens". A malformed file is an error, not a
silently-ignored config: a typo in ``role`` or a copied token must never quietly change
who can write. Edits are picked up without a restart because the cache key includes the
file's mtime and size.
"""

import hmac
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from app.config import get_settings

ROLES = ("admin", "viewer")


class UsersConfigError(ValueError):
    """users.yaml is present but unusable; the API refuses to guess a role."""


@dataclass(frozen=True)
class ApiUser:
    name: str
    role: str
    token: str


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int, size: int) -> tuple[ApiUser, ...]:
    target = Path(path)
    if not target.exists():
        return ()
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise UsersConfigError(f"{path} 不是映射结构")
    entries = raw.get("users") or []
    if not isinstance(entries, list):
        raise UsersConfigError(f"{path} 的 users 必须是列表")
    users: list[ApiUser] = []
    seen_tokens: set[str] = set()
    seen_names: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise UsersConfigError(f"{path} 的 users[{index}] 不是映射结构")
        name = str(entry.get("name") or "").strip()
        token = str(entry.get("token") or "").strip()
        role = str(entry.get("role") or "viewer").strip().lower()
        if not name:
            raise UsersConfigError(f"{path} 的 users[{index}] 缺少 name")
        if not token:
            raise UsersConfigError(f"{path} 的 users[{index}]（{name}）缺少 token")
        if role not in ROLES:
            raise UsersConfigError(f"{path} 的 users[{index}]（{name}）的 role 不认识：{role}（只支持 admin/viewer）")
        if token in seen_tokens:
            raise UsersConfigError(f"{path} 里 users[{index}]（{name}）的 token 与前面的条目重复")
        if name in seen_names:
            raise UsersConfigError(f"{path} 里 name 重复：{name}")
        seen_tokens.add(token)
        seen_names.add(name)
        users.append(ApiUser(name=name, role=role, token=token))
    return tuple(users)


def load_api_users(path: str | Path | None = None) -> tuple[ApiUser, ...]:
    """Load the per-user token list, defaulting to ``USERS_CONFIG``."""
    target = Path(path) if path is not None else get_settings().users_path
    resolved = target.resolve()
    try:
        stat = resolved.stat()
    except FileNotFoundError:
        return _load(str(resolved), 0, 0)
    return _load(str(resolved), stat.st_mtime_ns, stat.st_size)


def find_user(token: str | None, users: tuple[ApiUser, ...]) -> ApiUser | None:
    if not token:
        return None
    for user in users:
        if hmac.compare_digest(token, user.token):
            return user
    return None
