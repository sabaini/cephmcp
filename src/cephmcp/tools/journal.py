"""The journal of changes made through this server, and undoing them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any

from anyio import Lock
from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from .. import guard, timeline
from ..app import App, UsageError
from ..ceph import CephError
from ..history import Change
from ..redact import command_line
from ..render import compact, table
from .history import window

# The arguments that say what a change was made to, as opposed to what it set.
SUBJECT = ("pool", "name", "osd", "who", "option", "flag", "host")


def targets(change: Change) -> set[str]:
    """The OSDs and hosts that a flag was changed for; none: the whole cluster."""
    names = [str(t) for t in change.arguments.get("targets") or []]
    return {f"osd.{name}" if name.isdecimal() else name for name in names}


def noout_for(change: Change) -> set[str] | None:
    """Whom a change sets or clears noout for, empty for the whole cluster; None
    if it doesn't."""
    if change.tool == "maintenance_enter":
        return {str(change.arguments.get("host"))}
    if change.tool == "cluster_flags" and change.arguments.get("flag") == "noout":
        return targets(change)
    return None


def whole_pool(change: Change) -> str | None:
    """The pool that a change created or deleted."""
    if change.tool not in ("pool_create", "pool_delete"):
        return None
    return change.arguments.get("name") or change.arguments.get("pool")


def same_thing(one: Change, other: Change) -> bool:
    """Whether two changes are about the same thing, in part at least: undoing
    the first would then undo some of the second as well."""
    if one.tool != other.tool:
        mine, others = noout_for(one), noout_for(other)
        if mine is not None and others is not None:
            # Of the whole cluster it is what a host in maintenance relies on, too.
            return not mine or not others or bool(mine & others)
        pool = whole_pool(other)
        # A pool that was created anew isn't the one that was changed.
        return pool is not None and pool == one.arguments.get("pool")
    if any(str(one.arguments.get(k)) != str(other.arguments.get(k)) for k in SUBJECT):
        return False
    mine, others = targets(one), targets(other)
    # A flag of the whole cluster is another one than that of a single host.
    return bool(mine & others) or not (mine or others)


def register(server: MCPServer, app: App) -> None:
    history = app.history

    def shown(step: Sequence[str]) -> str:
        return command_line(step, secrets=app.settings.allow_secrets)

    def undo_state(change: Change) -> str:
        if change.undone_by:
            return f"undone by change {change.undone_by}"
        if change.undoes:
            return f"is the undo of change {change.undoes}"
        if change.outcome != "done":
            return "nothing to undo"
        return "available" if change.undo else "not automatic"

    @app.tool(server, title="Changes made through this server")
    async def change_log(
        change_id: Annotated[
            int | None,
            Field(description="Show this change in full: arguments, commands, undo commands."),
        ] = None,
        since: Annotated[
            str, Field(description="How far back to list, e.g. '-1d' or '-30d'.")
        ] = "-30d",
        limit: Annotated[int, Field(ge=1, le=500)] = 30,
    ) -> dict[str, Any]:
        """The journal of what this server changed on the cluster, newest first:
        when, through which tool, for which client, the commands that were run,
        whether it worked, and whether it can be undone with change_undo.

        It covers changes made through this server only. For everything that
        happened to the cluster, whoever did it, use what_changed.
        """
        store = await history.store()
        if change_id is not None:
            change = await history.call(store.change, change_id)
            if change is None:
                raise UsageError(f"there is no change {change_id}")
            return compact(
                {
                    "change": change.id,
                    "time": timeline.fmt_time(change.ts),
                    "tool": change.tool,
                    "summary": app.scrub(change.summary),
                    "outcome": app.scrub(change.outcome),
                    "client": change.client,
                    "arguments": change.arguments,
                    # Older entries have the secrets that were in them.
                    "commands": [shown(c.split(" ")) for c in change.commands],
                    "undo": undo_state(change),
                    "undo_commands": [shown(step) for step in change.undo],
                }
            )
        start, end = window(since, "now", app.clock())
        changes = await history.call(store.changes, start, end, limit + 1)
        rows = [
            {
                "change": c.id,
                "time": timeline.fmt_time(c.ts),
                "tool": c.tool,
                "summary": app.scrub(c.summary),
                "outcome": app.scrub(c.outcome),
                "undo": undo_state(c),
                "client": c.client or None,
            }
            for c in changes
        ]
        out = table(rows[:limit])
        out["count"] = min(len(rows), limit)
        if len(rows) > limit:
            # One more than asked for was fetched, to know whether there is more.
            out["truncated"] = f"the newest {limit} are shown; raise limit or shorten since"
        if not rows:
            out["note"] = (
                "No changes on record"
                + ("" if app.settings.state_dir else " (the journal is kept in memory only)")
                + "."
            )
        return out

    if not app.settings.admin:
        return
    one_at_a_time = Lock()

    @app.tool(server, title="Undo a change", read_only=False)
    async def change_undo(
        ctx: Context,
        change_id: Annotated[int, Field(description="The change to undo, from change_log.")],
    ) -> dict[str, Any]:
        """Undo a change made through this server, by running the commands that
        were recorded for restoring the previous state: the previous value of
        a pool or configuration setting, the previous weight of an OSD, the
        opposite flag or in/out state, leaving maintenance.

        Changes are undone newest first: a change cannot be undone while a
        later change to the same thing stands. Creating or deleting a pool, and
        free-form commands, have no automatic undo. The undo is journaled itself.
        """
        app.policy.require("write", "undoing a change")
        async with one_at_a_time:
            store = await history.store()
            change = await history.call(store.change, change_id)
            if change is None:
                raise UsageError(f"there is no change {change_id}; change_log lists them")
            if change.outcome != "done":
                raise UsageError(f"change {change_id} did not succeed ({change.outcome})")
            if change.undone_by:
                raise UsageError(
                    f"change {change_id} was already undone, by change {change.undone_by}"
                )
            if not change.undo:
                raise UsageError(
                    f"no automatic undo is recorded for change {change_id} ({change.tool}: "
                    f"{change.summary})"
                )
            later = [
                c
                for c in await history.call(store.changes_since, change.id)
                if c.outcome == "done"
                and not c.undone_by
                and not c.undoes
                and same_thing(c, change)
            ]
            if later:
                raise UsageError(
                    f"change {later[0].id} was made later to the same thing ({later[0].summary}); "
                    "undo that one first"
                )
            ran: list[Sequence[str]] = []
            outputs = []
            client = guard.client_name(ctx)
            summary = f"undo of change {change_id}: {change.summary}"
            # All of it or nothing, as far as that is known beforehand.
            for tool, *args in change.undo:
                if tool == "microceph":
                    app.policy.check_microceph(args)
                else:
                    await app.policy.check_ceph(args)
            try:
                for step in change.undo:
                    ran.append(step)
                    if step[0] == "microceph":
                        result = await app.microceph.run(step[1:], timeout=600)
                    else:
                        result = await app.ceph.run(step[1:], timeout=300)
                    output = (result.stdout.strip() + "\n" + result.stderr.strip()).strip()
                    if output:
                        outputs.append(output)
            except CephError as exc:
                await app.journal(
                    "change_undo",
                    summary,
                    commands=[command_line(step) for step in ran],
                    outcome=f"failed: {exc}",
                    client=client,
                )
                raise
            number = await app.journal(
                "change_undo",
                summary,
                commands=[command_line(step) for step in ran],
                client=client,
                undoes=change_id,
            )
        return compact(
            {
                "undone": change_id,
                "ran": [shown(step) for step in ran],
                "output": "\n".join(outputs) or None,
                "change": number,
            }
        )
