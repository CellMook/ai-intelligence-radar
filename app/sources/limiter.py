"""Per-host politeness limiter for outbound source requests.

The limiter only tracks *when* a host may next be contacted; the interval itself is
passed in by the caller (it comes from settings), so one process-wide instance can be
shared by every RSS fetch in a run. Redirect hops go through the same instance because
each hop is a real request to that host.

No lock is needed: the reservation below has no ``await`` between the read and the
write of ``_next_at``, and asyncio only switches tasks at await points, so the
check-and-reserve is atomic. Concurrent callers to one host reserve successive slots
and then sleep until their slot is due, instead of all waking at the same instant.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable


class HostRateLimiter:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._next_at: dict[str, float] = {}

    async def acquire(self, host: str, min_interval: float) -> float:
        """Reserve the next request slot for ``host`` and wait until it is due.

        Returns the number of seconds waited (0 when the host was idle). A
        ``min_interval`` of zero or less disables spacing.
        """
        if min_interval <= 0:
            return 0.0
        host = host.lower()
        now = self._clock()
        due = max(now, self._next_at.get(host, 0.0))
        self._next_at[host] = due + min_interval
        wait = due - now
        if wait > 0:
            await self._sleep(wait)
        return wait


_DEFAULT_LIMITER = HostRateLimiter()


def get_host_limiter() -> HostRateLimiter:
    """Process-wide limiter, so two feeds on one host share their spacing."""
    return _DEFAULT_LIMITER
