"""One question to the whole cluster: its slowest operations, and what they waited for."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from .. import timeline
from ..app import App, UsageError
from ..render import compact, limited, num, pct, table
from ..slowops import (
    MOST_SKEW,
    WAY,
    Cause,
    End,
    HostAnswer,
    Operation,
    OsdHelpers,
    Records,
    Waits,
    by_osd,
    causes_of,
    ends,
    host_in,
)
from .common import window

_CLIENT = re.compile(r"client\.\d{1,20}")
MOST_SUMMARY = 10


def _waited_for(cause: Cause) -> str:
    if cause.leg is not None:
        start, end = cause.leg
        return f"{cause.why}, from {'the client' if start is None else f'osd.{start}'} to osd.{end}"
    if not cause.osds:
        return cause.why
    names = " or ".join(f"osd.{osd}" for osd in cause.osds)
    return f"{names}: {cause.why}"


def slowest_rows(ops: list[Operation], causes: dict[str, Cause]) -> list[dict[str, Any]]:
    return [
        {
            "time": timeline.fmt_time(op.at),
            "ms": num(op.ms, 1),
            "what": op.what if op.done else f"{op.what}, still under way",
            "osd": f"osd.{op.osd}",
            "waited_for": _waited_for(causes[op.request]),
            "touches": op.image or None,
            "client": op.client,
            "address": op.address or None,
            "pg": op.pg or None,
            "received_ms": op.received_ms,
            "queued_ms": op.queued_ms,
            "own_ms": op.own_ms,
            "copies_ms": op.copies_ms,
            "copies_on": ", ".join(f"osd.{osd}" for osd in op.copies_on) or None,
        }
        for op in ops
    ]


def osd_rows(waits: list[Waits], host_of: dict[int, str], total: int) -> list[dict[str, Any]]:
    return [
        {
            "osd": f"osd.{w.osd}",
            "host": host_of.get(w.osd),
            "operations": w.operations,
            "share_pct": pct(w.operations, total, 0),
            "seconds": num(w.seconds, 2),
            "why": ", ".join(f"{why} ({n})" for why, n in Counter(w.why).most_common()),
            "likely_only": w.likely or None,
            "took_part_in": w.took_part,
        }
        for w in waits
    ]


def way_rows(found: list[End], told: int) -> list[dict[str, Any]]:
    return [
        {
            "host": end.name,
            "operations": end.operations,
            "share_pct": pct(end.operations, told, 0),
            "other_ends": ", ".join(
                f"{name} ({n})" for name, n in Counter(end.others).most_common(5)
            ),
        }
        for end in found
    ]


def client_rows(ops: list[Operation]) -> list[dict[str, Any]]:
    of: dict[str, list[Operation]] = defaultdict(list)
    for op in ops:
        of[op.client].append(op)
    rows = [
        {
            "client": client,
            "address": next((op.address for op in its if op.address), None),
            "operations": len(its),
            "seconds": num(sum(op.ms for op in its) / 1000, 2),
            "touches": ", ".join(
                name for name, _ in Counter(op.image for op in its if op.image).most_common(3)
            )
            or None,
        }
        for client, its in of.items()
    ]
    rows.sort(key=lambda r: (-r["seconds"], r["client"]))
    return rows


def notes_on(answers: list[HostAnswer]) -> list[str]:
    notes = []
    silent = [a for a in answers if a.problem]
    if silent:
        names = ", ".join(a.host or a.url for a in silent[:8])
        names += ", ..." if len(silent) > 8 else ""
        notes.append(
            f"{len(silent)} of {len(answers)} hosts told nothing ({names}: {silent[0].problem}). "
            "Operations of their OSDs are missing, and copies stored there can't be told apart."
        )
    clocks = sorted((a for a in answers if not a.problem), key=lambda a: a.ahead)
    if clocks and (apart := clocks[-1].ahead - clocks[0].ahead) > MOST_SKEW:
        notes.append(
            f"The clock of {clocks[-1].host} is {apart:.0f}s ahead of that of {clocks[0].host}: "
            "an operation and its copies are hard to compare then, so on_the_way may be wrong "
            "for them. Set the clocks right (chrony, NTP)."
        )
    return notes


def register(server: MCPServer, app: App) -> None:
    helpers = OsdHelpers(app.settings, app.http, app.metrics)

    @app.tool(server, title="Slowest operations of the cluster")
    async def slow_ops(
        since: Annotated[
            str,
            Field(
                description="Start of the period: relative ('-10m', '-2h'), epoch seconds or a "
                "time like 2026-11-11T14:00:00Z. Records reach back a day."
            ),
        ] = "-10m",
        until: Annotated[str, Field(description="End of the period; default now.")] = "now",
        what: Annotated[
            Literal["any", "read", "write"], Field(description="Only reads, or only writes.")
        ] = "any",
        at_least_ms: Annotated[
            float, Field(ge=0, le=1e6, description="Leave out operations faster than this.")
        ] = 50,
        osd: Annotated[
            int | None,
            Field(ge=0, description="Only operations this OSD took part in, e.g. 3 for osd.3."),
        ] = None,
        client: Annotated[
            str | None, Field(description="Only operations of this client, e.g. 'client.4567'.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=200, description="Operations to list.")] = 20,
    ) -> dict[str, Any]:
        """The slowest client operations of the whole cluster in one call, and
        what they waited for: the tool for "who made those writes slow", the disk
        or the network, and for whom they were slow.

        `waited_for` names the OSDs that held operations up, by its own drives
        or its queue. A write waits until every copy is stored, so the OSD a
        client wrote to is often not the slow one: its record is put together
        with those of the copies. `likely_only`: of several OSDs it was one, and
        this is the one that others waited for. An OSD that `took_part_in`
        nearly all of them is suspicious too.

        `on_the_way` counts those that no OSD held up: their data or its
        confirmation took long between hosts, as when a network loses packets.
        `hosts` are the ends of those ways, where they can be told; one that is
        at an end of nearly all of them, with several others, is where to look:
        its link, port or card. `slowest` lists the operations
        with where the time went, `clients` whose they were. Times are UTC.

        Needs the stordash helper on the OSD hosts; without it use daemon_ops,
        one OSD at a time, if the server's Ceph identity allows that. Each OSD
        remembers its slowest operations only, so counts say how slowness is
        spread, not how many operations there were.
        """
        if client is not None and not _CLIENT.fullmatch(client):
            raise UsageError(f"{client!r} is not a client id (expected something like client.4567)")
        start, end = window(since, until, app.clock())
        answers = await helpers.read()
        told = [a for a in answers if not a.problem]
        if not told:
            if answers:
                why = f" ({answers[0].host or answers[0].url}: {answers[0].problem})"
            elif not app.settings.discover_exporters:
                why = " (they aren't looked for with --no-discover: name them, --osd-helper-url)"
            else:
                why = ""
            raise UsageError(
                f"No OSD host gives its operations{why}. This needs the stordash helper on the "
                "OSD hosts (helper/install.sh in stordash), which names this server's address."
            )
        host_of = {osd: a.host for a in told for osd in a.osds}
        every = [op for a in told for op in a.operations]
        records = Records(every)
        # Every operation of the period counts for whom others waited; what was asked for is shown.
        ops = [
            op
            for op in every
            if op.what != "copy" and start <= op.at + op.ms / 1000 and op.at <= end
            if op.ms >= at_least_ms
        ]
        causes, likely = causes_of(ops, records)
        chosen = [
            op
            for op in ops
            if (what == "any" or op.what == what)
            and (client is None or op.client == client)
            and (osd is None or osd == op.osd or osd in op.copies_on)
        ]
        waits = by_osd(chosen, causes, likely)
        chosen.sort(key=lambda op: -op.ms)
        images = Counter(op.image for op in chosen if op.image)
        out: dict[str, Any] = {
            "period": {"from": timeline.fmt_time(start), "to": timeline.fmt_time(end)},
            "operations": len(chosen),
        }
        if chosen:
            people = client_rows(chosen)
            out["waited_for"] = table(osd_rows(waits[:MOST_SUMMARY], host_of, len(chosen)))
            late = [op for op in chosen if causes[op.request].why == WAY]
            if late:
                found, told_of = ends(late, causes, host_of, {host_in(a.url): a.host for a in told})
                out["on_the_way"] = {
                    "operations": len(late),
                    "share_pct": pct(len(late), len(chosen), 0),
                    "seconds": num(sum(op.ms for op in late) / 1000, 2),
                    "ends_known": told_of,
                    "hosts": table(way_rows(found[:MOST_SUMMARY], told_of)),
                }
            out["clients"] = limited(people, MOST_SUMMARY, what="clients")
            if len(images) > 1:
                out["touched"] = [f"{name} ({n})" for name, n in images.most_common(MOST_SUMMARY)]
            out["slowest"] = limited(slowest_rows(chosen, causes), limit, what="operations")
        else:
            out["note"] = f"no operation of {at_least_ms:g} ms or more is on record in this period"
        out["osds_told"] = len(host_of)
        out["notes"] = notes_on(answers)
        return compact(out)
