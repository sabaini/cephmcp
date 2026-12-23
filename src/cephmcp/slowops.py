"""The slowest operations of the whole cluster, and which OSD they waited for.

Over the network an OSD tells its operations only to a Ceph identity that may do
anything to it, which this server had better not have. So it asks no OSD: where
the stordash helper runs on the OSD hosts, each host gives the slowest
operations of its OSDs over HTTP (`/operations`), reduced to times and ids.

What no host knows alone is put together here. A client's write is done once
every copy is stored, so one that was slow on one OSD often waited for another:
the records of the copies, on their own OSDs, tell for which.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .ceph import gather
from .config import Settings
from .http import Http, HttpError
from .metrics import DISCOVERY_TTL, MAX_PROBE_HOSTS, PROBE_TIMEOUT, MetricsHub

READ_TIMEOUT = 10.0

# Records come from other hosts and end up before a model: nothing passes that
# isn't formed as the helper forms it.
_SHAPES = {
    "request": re.compile(r"client\.\d{1,20}\.\d{1,20}:\d{1,20}"),
    "client": re.compile(r"client\.\d{1,20}"),
    "address": re.compile(r"[0-9a-fA-F.:]{2,45}"),
    "pg": re.compile(r"\d{1,20}\.[0-9a-f]{1,8}"),
    "of": re.compile(r"rbd|rgw|cephfs|bench"),
    "id": re.compile(r"[0-9a-f.-]{1,80}"),
}
_TIMES = ("received_ms", "queued_ms", "own_ms", "copies_ms")


@dataclass(frozen=True)
class Operation:
    """One operation as the OSD that did it remembers it."""

    osd: int
    what: str
    """read, write, or copy: storing another OSD's write."""
    request: str
    """The client's request it belongs to: a write and its copies share it."""
    client: str
    at: float
    ms: float
    done: bool = True
    """False: it was still under way when the OSD was asked."""
    address: str = ""
    pg: str = ""
    of: str = ""
    id: str = ""
    received_ms: float | None = None
    """Until it had arrived whole."""
    queued_ms: float | None = None
    """In the OSD's own queue."""
    own_ms: float | None = None
    """From then until it was stored on the OSD's own drives, or read from them."""
    copies_ms: float | None = None
    """From then until the last copy was stored elsewhere."""
    copies_on: tuple[int, ...] = ()

    @property
    def image(self) -> str:
        """What it belongs to, for people: 'rbd image id 3a77…', as io_top says it."""
        names = {
            "rbd": f"rbd image id {self.id}",
            "rgw": f"rgw bucket marker {self.id}",
            "cephfs": f"cephfs inode {self.id}",
            "bench": "rados bench",
        }
        return names.get(self.of, "")


def parse(record: Any) -> Operation | None:
    """A record of the helper; None for one that isn't formed as they are."""
    if not isinstance(record, Mapping) or record.get("what") not in ("read", "write", "copy"):
        return None
    texts = {}
    for name, shape in _SHAPES.items():
        value = record.get(name, "")
        if not isinstance(value, str) or (value and not shape.fullmatch(value)):
            return None
        texts[name] = value
    times = {name: record.get(name) for name in _TIMES}
    numbers = [record.get("at"), record.get("ms"), *(v for v in times.values() if v is not None)]
    copies = record.get("copies_on") or []
    osd = record.get("osd")
    if (
        not texts["request"]
        or not texts["client"]
        or not all(type(n) in (int, float) for n in numbers)
        or not isinstance(copies, list)
        or not all(type(n) is int and n >= 0 for n in [osd, *copies])
    ):
        return None
    return Operation(
        osd=osd,
        what=str(record["what"]),
        at=float(record["at"]),
        ms=float(record["ms"]),
        done=record.get("done") is not False,
        copies_on=tuple(copies),
        **texts,
        **times,
    )


# --------------------------------------------------------------- what they waited for

DRIVES, QUEUE, WAY, UNKNOWN = "its drives", "its queue", "the way there", "unknown"
HALF = 0.5
"""What takes this part of the time is what the time went into."""


MEMORY = 300.0
"""Seconds from an operation on in which what its OSD remembers says something of
it: well within the ten minutes in which an OSD compares them."""


@dataclass(frozen=True)
class Cause:
    """What most of the time of an operation went into."""

    osds: tuple[int, ...]
    """The OSD it waited for; several: one of them; none: no OSD."""
    why: str
    leg: tuple[int | None, int] | None = None
    """On the way: from which OSD to which (none: from the client), if that can be told."""


class Records:
    """What the OSDs told of the copies they stored for others, and what follows
    from what they didn't tell."""

    def __init__(self, ops: Iterable[Operation] = ()):
        self._copies: dict[tuple[str, int], Operation] = {}
        self._of: dict[int, list[Operation]] = defaultdict(list)
        for op in ops:
            self._of[op.osd].append(op)
            if op.what == "copy":
                self._copies[op.request, op.osd] = op

    def copy(self, request: str, osd: int) -> Operation | None:
        return self._copies.get((request, osd))

    def would_tell(self, osd: int, at: float, ms: float) -> bool:
        """Whether the OSD would have told of an operation that took so long. It
        remembers its slowest ones, so if it kept a faster one that came later,
        it would have. One that came before may have been told and dropped by then."""
        return any(op.ms < ms and 0 <= op.at - at <= MEMORY for op in self._of.get(osd, ()))

    def usual_why(self, osd: int, at: float) -> str:
        """What the copies that the OSD stored slowly around then waited for mostly."""
        near = [
            _spent(op)
            for op in self._of.get(osd, ())
            if op.what == "copy" and abs(op.at - at) <= MEMORY
        ]
        return max(sorted(set(near)), key=near.count) if near else UNKNOWN


def _spent(op: Operation) -> str:
    """What most of the time that an operation spent at its OSD went into."""
    if (op.queued_ms or 0) >= HALF * op.ms:
        return QUEUE
    return WAY if (op.received_ms or 0) >= HALF * op.ms else DRIVES


def cause(op: Operation, records: Records) -> Cause:
    """What a client's operation waited for most, by its own times and by what
    the OSDs told of its copies."""
    if op.done:
        long = HALF * op.ms
        spent = _spent(op)
        if spent != DRIVES:
            return Cause((op.osd,), QUEUE) if spent == QUEUE else Cause((), WAY, (None, op.osd))
        waited = op.copies_ms or 0
        if waited < long or (op.own_ms or 0) >= HALF * waited:
            return Cause((op.osd,), DRIVES if (op.own_ms or 0) >= long else UNKNOWN)
    elif op.queued_ms is None and op.received_ms is not None:
        return Cause((op.osd,), QUEUE)
    elif op.own_ms is None:
        return Cause((op.osd,), DRIVES)
    else:
        waited = op.ms
    # Its own drives were done long before: it waited for the copies.
    known = {osd: c for osd in op.copies_on if (c := records.copy(op.request, osd)) is not None}
    slow = [c for c in known.values() if c.ms >= HALF * waited]
    if slow:
        worst = max(slow, key=lambda c: c.ms)
        spent = _spent(worst)
        # An OSD counts from the first byte: one that arrived slowly was slowed down on the way.
        return Cause((), WAY, (op.osd, worst.osd)) if spent == WAY else Cause((worst.osd,), spent)
    silent = tuple(
        osd
        for osd in op.copies_on
        if osd not in known and not records.would_tell(osd, op.at, HALF * waited)
    )
    # Every copy was stored quickly once it was there: the time went between the hosts.
    if not silent:
        return Cause((), WAY)
    whys = {records.usual_why(osd, op.at) for osd in silent}
    why = whys.pop() if len(whys) == 1 else UNKNOWN
    return Cause((), WAY) if why == WAY else Cause(silent, why)


@dataclass
class Waits:
    """What was waited for at one OSD."""

    osd: int
    operations: int = 0
    seconds: float = 0.0
    likely: int = 0
    """Those of them that waited for one of several, of which this is the likeliest."""
    took_part: int = 0
    why: dict[str, int] = field(default_factory=lambda: defaultdict(int))


def by_osd(ops: Iterable[Operation], records: Records) -> tuple[list[Waits], dict[str, Cause]]:
    """Per OSD what clients' operations waited for there, most first, and the
    cause of each by its request. Where it was one of several OSDs, the one that
    others certainly waited for most is taken, if any stands out."""
    ops = list(ops)
    found: dict[int, Waits] = {}

    def of(osd: int) -> Waits:
        return found.setdefault(osd, Waits(osd))

    causes = {op.request: cause(op, records) for op in ops}
    for op in ops:
        for osd in {op.osd, *op.copies_on}:
            of(osd).took_part += 1
        its = causes[op.request]
        if len(its.osds) == 1:
            of(its.osds[0]).operations += 1
            of(its.osds[0]).seconds += op.ms / 1000
            of(its.osds[0]).why[its.why] += 1
    certain = {osd: waits.operations for osd, waits in found.items()}
    part = {osd: waits.took_part for osd, waits in found.items()}
    for op in ops:
        its = causes[op.request]
        if len(its.osds) < 2:
            continue
        ranked = sorted(its.osds, key=lambda o: (certain[o], part[o]), reverse=True)
        first, second = ranked[:2]
        if (certain[first], part[first]) == (certain[second], part[second]):
            continue
        why = records.usual_why(first, op.at)
        causes[op.request] = its = Cause((), WAY) if why == WAY else Cause((first,), why)
        if not its.osds:
            continue
        waits = of(first)
        waits.operations += 1
        waits.likely += 1
        waits.seconds += op.ms / 1000
        waits.why[its.why] += 1
    ranked_osds = sorted(found.values(), key=lambda w: (-w.seconds, w.osd))
    return [w for w in ranked_osds if w.operations], causes


@dataclass
class End:
    """A host, or a client's address, at one end of the ways that took long."""

    name: str
    operations: int = 0
    others: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    """What was at the other end, and how often."""


def ends(
    ops: Iterable[Operation],
    causes: Mapping[str, Cause],
    host_of: Mapping[int, str],
    host_at: Mapping[str, str],
) -> tuple[list[End], int]:
    """Who was at the ends of the ways that took long, most first, and of how
    many operations both ends are known. Data that is lost is sent again by who
    sent it, and so is what was only confirmed late: that one host is at an end
    of them all says more than the direction."""
    found: dict[str, End] = {}
    told = 0
    for op in ops:
        leg = causes[op.request].leg
        if leg is None:
            continue
        start = host_at.get(op.address, op.address) if leg[0] is None else host_of.get(leg[0], "")
        end = host_of.get(leg[1], "")
        if not start or not end:
            continue
        told += 1
        for name, other in {(start, end), (end, start)}:
            one = found.setdefault(name, End(name))
            one.operations += 1
            one.others[other] += 1
    return sorted(found.values(), key=lambda e: (-e.operations, e.name)), told


# --------------------------------------------------------------- reading them


@dataclass
class HostAnswer:
    host: str
    url: str
    at: float = 0.0
    osds: tuple[int, ...] = ()
    operations: list[Operation] = field(default_factory=list)
    problem: str = ""


class OsdHelpers:
    """The stordash helpers on the OSD hosts: found once, then read."""

    def __init__(self, settings: Settings, http: Http, metrics: MetricsHub):
        self._settings, self._http, self._metrics = settings, http, metrics
        self._known: list[tuple[str, str]] = []
        self._known_at = 0.0

    async def _candidates(self) -> list[tuple[str, str]]:
        """(host, URL) of each host that may run one; several of a host with several addresses."""
        s = self._settings
        if s.osd_helper_urls:
            return [(host_in(url), url.rstrip("/")) for url in s.osd_helper_urls]
        if self._known and self._metrics.now() - self._known_at < DISCOVERY_TTL:
            return self._known
        hosts = await self._metrics.cluster_hosts()
        return [
            (name, f"http://{f'[{ip}]' if ':' in ip else ip}:{s.osd_helper_port}")
            for ip, name in list(hosts.items())[:MAX_PROBE_HOSTS]
        ]

    async def _read(self, host: str, url: str, timeout: float) -> HostAnswer:
        answer = HostAnswer(host, url)
        try:
            response = await self._http.request("GET", f"{url}/operations", timeout=timeout)
        except HttpError as exc:
            answer.problem = str(exc)
            return answer
        if response.status_code == 403:
            answer.problem = (
                "its helper doesn't give operations to this server's address: name it with "
                "--operations-to where the helper is installed"
            )
            return answer
        try:
            said = json.loads(response.text) if response.status_code == 200 else None
        except ValueError:
            said = None
        if not isinstance(said, Mapping) or not isinstance(said.get("operations"), list):
            answer.problem = f"HTTP {response.status_code}, not an answer of the helper"
            return answer
        if isinstance(said.get("at"), int | float):
            answer.at = float(said["at"])
        answer.osds = tuple(o for o in said.get("osds") or [] if type(o) is int)
        answer.operations = [op for r in said["operations"] if (op := parse(r)) is not None]
        return answer

    async def read(self) -> list[HostAnswer]:
        """What each host answers, one answer a host. Hosts without a helper have a problem."""
        known = self._known and self._metrics.now() - self._known_at < DISCOVERY_TTL
        candidates = await self._candidates()
        timeout = READ_TIMEOUT if known or self._settings.osd_helper_urls else PROBE_TIMEOUT
        answers = await gather(*[lambda h=h, u=u: self._read(h, u, timeout) for h, u in candidates])
        best: dict[str, HostAnswer] = {}
        for answer in answers:
            # By any of its addresses.
            if answer.host not in best or (best[answer.host].problem and not answer.problem):
                best[answer.host] = answer
        found = [a for a in best.values() if not a.problem]
        if found and not known:
            # A host that didn't answer is asked again: it may be back.
            self._known = [(a.host, a.url) for a in best.values()]
            self._known_at = self._metrics.now()
        return sorted(best.values(), key=lambda a: a.host)


def host_in(url: str) -> str:
    return re.sub(r"^\w+://", "", url).rsplit(":", 1)[0].strip("[]")
