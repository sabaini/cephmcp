"""Whose turn it is: what several clients share is shared fairly.

A command on the cluster is a process on this host and a request to the monitors,
so only so many run at once. One client that asks for much would then have all of
them, and a simple question from another would wait for minutes. So:

- a client that has nothing running gets a place at once, whatever others do;
- a place that becomes free goes to the client with the fewest;
- calls that ask for more time than usual run beside the others, only a few for
  each client, and beyond that are refused rather than queued.

Clients are told apart by their address and the name they give. That keeps them
from getting in each other's way; it is no defence against one that wants to,
which could call itself something else each time.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any

import anyio
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext

client: ContextVar[str] = ContextVar("cephmcp_client", default="")
"""Who the work at hand is for; empty: the server itself."""

MOST_CLIENTS = 32
"""Places beyond the shared ones, for clients that have none."""
MOST_WAITING = 200
"""Of one client; a tool may need a dozen commands."""


class Busy(Exception):
    """This client asks for too much at once. Shown to the model."""


async def know_client(ctx: ServerRequestContext[Any, Any], call_next: CallNext) -> HandlerResult:
    """Middleware: notes whose request it is. A session won't do, as the newer
    protocol has a new one for each request."""
    address = getattr(getattr(ctx.request, "client", None), "host", None) or "local"
    params = getattr(ctx.session, "client_params", None)
    info = getattr(params, "client_info", None)
    token = client.set(f"{address} {getattr(info, 'name', '')}".strip())
    try:
        return await call_next(ctx)
    finally:
        client.reset(token)


class Places:
    """So many things at once, for all clients together."""

    def __init__(self, places: int):
        self._places = places
        self._running: Counter[str] = Counter()
        self._waiting: OrderedDict[str, deque[anyio.Event]] = OrderedDict()

    def _is_room(self, who: str) -> bool:
        total = self._running.total()
        return total < self._places or (
            not self._running[who] and total < self._places + MOST_CLIENTS
        )

    def _leave(self, who: str) -> None:
        self._running[who] -= 1
        if not self._running[who]:
            del self._running[who]
        self._next()

    def _next(self) -> None:
        """Lets in who may, those with the fewest places first and of them who
        waits longest."""
        while ready := [who for who in self._waiting if self._is_room(who)]:
            who = min(ready, key=lambda each: self._running[each])
            queue = self._waiting[who]
            self._running[who] += 1
            queue.popleft().set()
            # The next one of this client has its turn after the others.
            self._waiting.move_to_end(who)
            if not queue:
                del self._waiting[who]

    @asynccontextmanager
    async def one(self) -> AsyncIterator[None]:
        """A place, as soon as it is the client's turn."""
        who = client.get()
        if who not in self._waiting and self._is_room(who):
            self._running[who] += 1
        else:
            queue = self._waiting.setdefault(who, deque())
            if len(queue) >= MOST_WAITING:
                raise Busy(
                    f"{len(queue)} commands of this client are waiting already. "
                    "Wait for the calls under way before making more."
                )
            turn = anyio.Event()
            queue.append(turn)
            try:
                await turn.wait()
            except BaseException:
                if turn.is_set():
                    # It was this one's turn just as it gave up.
                    self._leave(who)
                else:
                    queue.remove(turn)
                    if not queue:
                        del self._waiting[who]
                raise
        try:
            yield
        finally:
            self._leave(who)


class LongCalls:
    """Calls that a client asked more time for than usual."""

    def __init__(self, each: int, total: int):
        self._each, self._total = each, total
        self._running: Counter[str] = Counter()

    @contextmanager
    def one(self) -> Iterator[None]:
        who = client.get()
        if self._running[who] >= self._each:
            raise Busy(
                f"{self._each} long calls of this client are running already, which is as many "
                "as it may have at once. Wait for one to end, or leave out the timeout."
            )
        if self._running.total() >= self._total:
            raise Busy(
                f"{self._total} long calls are running for all clients together, which is as "
                "many as there may be. Try again later, or leave out the timeout."
            )
        self._running[who] += 1
        try:
            yield
        finally:
            self._running[who] -= 1
            if not self._running[who]:
                del self._running[who]
