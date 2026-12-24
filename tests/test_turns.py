"""Several clients at one server: nobody waits because another one asks for much."""

from __future__ import annotations

import time
from typing import Any

import anyio
import pytest
from conftest import FakeCli, Harness
from mcp import Client
from mcp_types import Implementation

from cephmcp import ceph, turns
from cephmcp.turns import Busy, LongCalls, Places, client

pytestmark = pytest.mark.anyio


class Work:
    """Things that take a place and keep it until they are told to end."""

    def __init__(self, places: Places):
        self.places = places
        self.running: list[str] = []
        self.ends: dict[str, anyio.Event] = {}

    async def do(self, who: str, name: str) -> None:
        token = client.set(who)
        try:
            async with self.places.one():
                self.running.append(name)
                self.ends[name] = anyio.Event()
                await self.ends[name].wait()
                self.running.remove(name)
        finally:
            client.reset(token)

    async def end(self, name: str) -> None:
        self.ends[name].set()
        await anyio.wait_all_tasks_blocked()


async def test_who_has_nothing_gets_a_place_at_once() -> None:
    work = Work(Places(3))
    async with anyio.create_task_group() as tg:
        for n in range(6):
            tg.start_soon(work.do, "greedy", f"g{n}")
        await anyio.wait_all_tasks_blocked()
        assert work.running == ["g0", "g1", "g2"], "all of them, while nobody else is there"
        tg.start_soon(work.do, "other", "o0")
        tg.start_soon(work.do, "other", "o1")
        await anyio.wait_all_tasks_blocked()
        assert work.running == ["g0", "g1", "g2", "o0"]
        # What becomes free goes to who has the fewest.
        await work.end("g0")
        assert work.running == ["g1", "g2", "o0"], "one more than there are places had run"
        # Both have one: who waited longer, and after that the other.
        await work.end("g1")
        assert work.running == ["g2", "o0", "g3"]
        await work.end("g2")
        assert work.running == ["o0", "g3", "o1"]
        # From two and one, the next is for the one.
        await work.end("g3")
        assert work.running == ["o0", "o1", "g4"]
        tg.cancel_scope.cancel()
    assert not work.places._running and not work.places._waiting


async def test_giving_up_while_waiting() -> None:
    work = Work(Places(1))
    async with anyio.create_task_group() as tg:
        tg.start_soon(work.do, "a", "first")
        await anyio.wait_all_tasks_blocked()
        async with anyio.create_task_group() as waiting:
            waiting.start_soon(work.do, "a", "gives up")
            await anyio.wait_all_tasks_blocked()
            # Its turn comes in the moment in which it gives up.
            work.ends["first"].set()
            waiting.cancel_scope.cancel()
        tg.start_soon(work.do, "a", "next")
        await anyio.wait_all_tasks_blocked()
        assert work.running == ["next"]
        tg.cancel_scope.cancel()
    assert not work.places._running and not work.places._waiting


async def test_not_too_many_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(turns, "MOST_WAITING", 2)
    work = Work(Places(1))
    async with anyio.create_task_group() as tg:
        for n in range(3):
            tg.start_soon(work.do, "a", f"{n}")
        await anyio.wait_all_tasks_blocked()
        with pytest.raises(Busy, match="2 commands of this client are waiting"):
            await work.do("a", "one more")
        tg.cancel_scope.cancel()


async def test_long_calls_of_each_and_of_all() -> None:
    calls = LongCalls(2, 3)
    client.set("a")
    with calls.one(), calls.one():
        with pytest.raises(Busy, match="2 long calls of this client"), calls.one():
            pass
        client.set("b")
        with calls.one(), pytest.raises(Busy, match="3 long calls are running"), calls.one():
            pass
    client.set("a")
    with calls.one():
        pass
    client.set("")


class Slow(FakeCli):
    """A cluster on which some commands hang until they are let go."""

    def __init__(self) -> None:
        super().__init__()
        self.hanging = 0
        self.let_go = anyio.Event()

    async def __call__(self, argv: list[str], **options: Any) -> Any:
        if "hang" in argv:
            self.hanging += 1
            await self.let_go.wait()
            self.hanging -= 1
        return await super().__call__(argv, **options)


@pytest.fixture
def cli() -> Slow:
    cli = Slow()
    cli.responses["osd pool get hang size"] = "ok"
    return cli


@pytest.mark.parametrize("timeout", [None, 600])
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_a_simple_question_while_another_client_keeps_the_server_busy(
    harness: Any, cli: Slow, mode: Any, timeout: float | None
) -> None:
    """The finding of the review: eight long calls of one kept a status query of
    another waiting for more than 15 seconds."""
    busy: Harness = harness(client={"client_info": Implementation(name="busy", version="1"),
                                    "mode": mode})  # fmt: skip
    who = Implementation(name="other", version="1")
    failed: list[str] = []

    async def hang() -> None:
        failed_, text = await busy.raw(
            "ceph_command", args=["osd", "pool", "get", "hang", "size"], timeout=timeout
        )
        if failed_:
            failed.append(text)

    async with (
        busy,
        Client(busy.server, client_info=who, mode=mode) as other,
        anyio.create_task_group() as tg,
    ):
        for _ in range(20):
            tg.start_soon(hang)
        most = ceph.MAX_LONG_CALLS if timeout else ceph.MAX_CONCURRENT_COMMANDS
        with anyio.fail_after(10):
            while cli.hanging < most:
                await anyio.sleep(0.01)
        started = time.perf_counter()
        with anyio.fail_after(10):
            result = await other.call_tool("cluster_status", {})
        assert not result.is_error and "HEALTH" in result.content[0].text
        assert time.perf_counter() - started < 5
        if timeout:
            # Its own simple questions get through as well.
            with anyio.fail_after(10):
                await busy.call("cluster_status")
            assert len(failed) == 20 - ceph.MAX_LONG_CALLS
            assert "3 long calls of this client are running already" in failed[0]
        cli.let_go.set()
    assert cli.hanging == 0


async def test_a_long_answer_holds_up_nobody(harness: Any, cli: Slow) -> None:
    pgs = [{"pgid": f"1.{n:x}", "state": "active+clean", "x": "y" * 50} for n in range(100_000)]
    cli.set_json("pg dump", {"password": "x", "pg_stats": pgs})
    longest = last = 0.0
    async with harness() as h, anyio.create_task_group() as tg:

        async def watch() -> None:
            nonlocal longest, last
            last = time.perf_counter()
            while True:
                await anyio.sleep(0.01)
                now = time.perf_counter()
                longest, last = max(longest, now - last), now

        tg.start_soon(watch)
        failed, text = await h.raw("ceph_command", args=["pg", "dump"])
        assert not failed and "truncated" in text
        tg.cancel_scope.cancel()
    assert longest < 2
