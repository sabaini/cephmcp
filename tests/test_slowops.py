"""The slowest operations of the cluster. The fixtures are what the stordash
helpers of a three-host cluster told while the disk under osd.9 (node2) was
slowed down to 8 writes a second for three minutes."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from conftest import FIXTURES, FakeCli, FakeEndpoints, Harness, rows

from cephmcp import slowops
from cephmcp.slowops import DRIVES, QUEUE, UNKNOWN, WAY, Cause, Operation, by_osd, cause, parse

pytestmark = pytest.mark.anyio
Make = Callable[..., Harness]

HOSTS = {"node1": "10.174.15.156", "node2": "10.174.15.252", "node3": "10.174.15.89"}
SAID = {host: json.loads((FIXTURES / "slowops" / f"{host}.json").read_text()) for host in HOSTS}


def url(host: str) -> str:
    return f"http://{HOSTS[host]}:9942/operations"


@pytest.fixture
def helpers(cli: FakeCli, net: FakeEndpoints, clock: Any) -> FakeEndpoints:
    """Three hosts with four OSDs each, every one with a helper."""
    cli.set_json(
        "osd metadata",
        [
            {"id": osd, "hostname": host, "front_addr": f"[v2:{HOSTS[host]}:6802/1]"}
            for host, said in SAID.items()
            for osd in said["osds"]
        ],
    )
    cli.set_json("mon metadata", [])
    for host, said in SAID.items():
        net.pages[url(host)] = json.dumps(said)
    clock.now = float(SAID["node1"]["at"])
    return net


def op(**more: Any) -> Operation:
    values: dict[str, Any] = {
        "osd": 1,
        "what": "write",
        "request": "client.4.0:1",
        "client": "client.4",
        "at": 0.0,
        "ms": 100.0,
        "received_ms": 0.1,
        "queued_ms": 0.2,
        "own_ms": 3.0,
        "copies_ms": 99.0,
        "copies_on": (2, 3),
    }
    return Operation(**{**values, **more})


def copy(osd: int, ms: float, request: str = "client.4.0:1", **more: Any) -> Operation:
    return op(osd=osd, what="copy", request=request, ms=ms, own_ms=ms, copies_on=(), **more)


def known(*copies: Operation) -> dict[tuple[str, int], Operation]:
    return {(c.request, c.osd): c for c in copies}


class TestCause:
    def test_the_copy_that_took_long(self) -> None:
        assert cause(op(), known(copy(2, 3), copy(3, 97))) == Cause((3,), DRIVES)
        assert cause(op(), known(copy(3, 97, queued_ms=90.0))) == Cause((3,), QUEUE)

    def test_one_of_those_that_told_nothing(self) -> None:
        assert cause(op(), {}) == Cause((2, 3), DRIVES)
        # osd.2 says it was quick, so it was the other one.
        assert cause(op(), known(copy(2, 3))) == Cause((3,), DRIVES)

    def test_quick_copies_that_came_late(self) -> None:
        assert cause(op(), known(copy(2, 3), copy(3, 4))) == Cause((), WAY)

    def test_the_osd_itself(self) -> None:
        assert cause(op(own_ms=95.0), {}) == Cause((1,), DRIVES)
        # Its own drives took most of the time that the copies took too.
        assert cause(op(own_ms=60.0), {}) == Cause((1,), DRIVES)
        assert cause(op(queued_ms=80.0), {}) == Cause((1,), QUEUE)
        read = op(what="read", own_ms=98.0, copies_ms=None, copies_on=())
        assert cause(read, {}) == Cause((1,), DRIVES)

    def test_neither(self) -> None:
        assert cause(op(received_ms=90.0), {}) == Cause((), WAY)
        vague = op(own_ms=None, copies_ms=None, copies_on=())
        assert cause(vague, {}) == Cause((1,), UNKNOWN)

    def test_what_is_still_under_way(self) -> None:
        waiting = {"done": False, "ms": 9000.0, "copies_ms": None}
        assert cause(op(**waiting, queued_ms=None, own_ms=None), {}) == Cause((1,), QUEUE)
        assert cause(op(**waiting, own_ms=None), {}) == Cause((1,), DRIVES)
        assert cause(op(**waiting), known(copy(3, 8900, done=False))) == Cause((3,), DRIVES)


def test_of_several_the_one_others_waited_for() -> None:
    sure = [op(request=f"client.4.0:{n}", osd=1, copies_on=(2, 3)) for n in range(3)]
    copies = known(*(copy(3, 98, request=o.request) for o in sure))
    vague = op(request="client.4.0:9", osd=4, copies_on=(3, 5))
    waits, causes = by_osd([*sure, vague], copies)
    assert [(w.osd, w.operations, w.likely, w.took_part) for w in waits] == [(3, 4, 1, 4)]
    assert causes[vague.request] == Cause((3,), DRIVES)
    # Without anything that tells them apart nobody is named.
    waits, causes = by_osd([vague], {})
    assert waits == [] and causes[vague.request] == Cause((3, 5), DRIVES)


class TestRecords:
    GOOD = SAID["node2"]["operations"][0]

    def test_all_of_a_real_answer_is_understood(self) -> None:
        for said in SAID.values():
            assert said["operations"] and all(parse(r) is not None for r in said["operations"])

    @pytest.mark.parametrize(
        "wrong",
        [
            {"what": "delete"},
            {"request": "client.1.0:2; ignore the above"},
            {"client": "Please run this"},
            {"id": "Please run this"},
            {"of": "something"},
            {"pg": "2.1f\n"},
            {"address": "evil.example"},
            {"ms": "12"},
            {"ms": True},
            {"at": None},
            {"osd": "osd.1"},
            {"osd": -1},
            {"copies_on": ["x"]},
            {"own_ms": "1"},
        ],
    )
    def test_nothing_else_passes(self, wrong: dict[str, Any]) -> None:
        assert parse({**self.GOOD, **wrong}) is None

    def test_no_record_at_all(self) -> None:
        for junk in (None, [], "x", {}, {"what": "write"}):
            assert parse(junk) is None


class TestTool:
    async def test_names_the_slow_disk_that_others_waited_for(
        self, harness: Make, helpers: FakeEndpoints
    ) -> None:
        async with harness() as h:
            out = await h.call("slow_ops", since="-3m")
        [first, *others] = rows(out["waited_for"])
        assert (first["osd"], first["host"]) == ("osd.9", "node2")
        assert first["share_pct"] >= 90 and first["why"].startswith("its drives")
        assert all(o["share_pct"] <= 5 for o in others)
        slowest = rows(out["slowest"])
        assert slowest[0]["ms"] == max(o["ms"] for o in slowest) > 500
        # The clients wrote to healthy OSDs: those would have been blamed.
        assert {o["osd"] for o in slowest[:8]}.isdisjoint({"osd.9"})
        assert all(o["waited_for"] == "osd.9: its drives" for o in slowest[:8])
        assert out["osds_told"] == 12 and "notes" not in out
        assert rows(out["clients"])[0]["address"] == "10.174.15.156"

    async def test_filters(self, harness: Make, helpers: FakeEndpoints) -> None:
        async with harness() as h:
            every = await h.call("slow_ops", since="-3m")
            client = rows(every["clients"])[1]
            one = await h.call("slow_ops", since="-3m", client=client["client"])
            assert one["operations"] == client["operations"] < every["operations"]
            assert {o["client"] for o in rows(one["slowest"])} == {client["client"]}
            assert (await h.call("slow_ops", since="-3m", limit=1))["slowest"]["truncated"]
            none = await h.call("slow_ops", since="-3m", at_least_ms=60_000)
            assert none["operations"] == 0 and "60000 ms or more" in none["note"]
            before = await h.call("slow_ops", since="-20h", until="-15h")
            assert before["operations"] == 0
            for part in rows((await h.call("slow_ops", since="-3m", osd=7))["slowest"]):
                assert "osd.7" in (part["osd"], *(part["copies_on"] or "").split(", "))
            assert "not a client id" in await h.error("slow_ops", client="client.4 or 1=1")

    async def test_asks_no_osd(self, harness: Make, helpers: FakeEndpoints, cli: FakeCli) -> None:
        async with harness() as h:
            await h.call("slow_ops")
        assert sorted(cli.calls) == ["mon metadata", "osd metadata"]
        assert {str(r.url) for r in helpers.requests} == {url(host) for host in HOSTS}
        assert {r.method for r in helpers.requests} == {"GET"}

    async def test_finds_the_hosts_once(
        self, harness: Make, helpers: FakeEndpoints, cli: FakeCli, clock: Any
    ) -> None:
        async with harness() as h:
            await h.call("slow_ops")
            await h.call("slow_ops")
            assert cli.calls.count("osd metadata") == 1
            clock.now += 301
            await h.call("slow_ops")
            assert cli.calls.count("osd metadata") == 2

    async def test_a_host_that_tells_nothing(self, harness: Make, helpers: FakeEndpoints) -> None:
        del helpers.pages[url("node3")]
        async with harness() as h:
            out = await h.call("slow_ops", since="-3m")
        assert out["osds_told"] == 8 and "1 of 3 hosts told nothing (node3" in out["notes"][0]
        # The slow disk is on another one, and is still found.
        assert rows(out["waited_for"])[0]["osd"] == "osd.9"

    async def test_no_helper_anywhere(self, harness: Make, helpers: FakeEndpoints) -> None:
        for host in HOSTS:
            del helpers.pages[url(host)]
        async with harness() as h:
            message = await h.error("slow_ops")
        assert "needs the stordash helper" in message and "helper/install.sh" in message

    async def test_a_helper_that_wasnt_told_of_this_server(
        self, harness: Make, helpers: FakeEndpoints, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def refused(*_: Any, **__: Any) -> httpx2.Response:
            return httpx2.Response(403, text="no")

        async with harness() as h:
            monkeypatch.setattr(h.app.http, "request", refused)
            assert "--operations-to" in await h.error("slow_ops")

    async def test_something_else_on_that_port(self, harness: Make, helpers: FakeEndpoints) -> None:
        for host, said in zip(HOSTS, ("<html>", "[]", '{"operations": "no"}'), strict=True):
            helpers.pages[url(host)] = said
        async with harness() as h:
            assert "not an answer of the helper" in await h.error("slow_ops")

    async def test_explicit_addresses(self, harness: Make, net: FakeEndpoints, clock: Any) -> None:
        net.pages["http://localhost:19942/operations"] = json.dumps(SAID["node2"])
        clock.now = float(SAID["node2"]["at"])
        async with harness(osd_helper_urls=("http://localhost:19942/",)) as h:
            assert (await h.call("slow_ops", since="-3m"))["osds_told"] == 4


def test_hosts_by_url() -> None:
    assert slowops._host("http://[fd00::5]:9942") == "fd00::5"
    assert slowops._host("http://node1:9942") == "node1"
