"""The escape hatch: run any ceph command the server's mode permits."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from pydantic import Field

from .. import guard
from ..app import App, UsageError
from ..ceph import CephError, decoded
from ..policy import split_args
from ..redact import command_line
from ..render import table

# Settings and service specifications, whose values may be anything. In Ceph's
# tables and YAML a value can't be told for sure from what stands around it, so
# these are read as data, whichever format was asked for.
AS_DATA = ("dump", "log", "show", "show-with-defaults")
MOST_ARGS = 1000
MOST_INPUT = 4 * 1024 * 1024
"""Characters. A CRUSH map or a service specification has some ten thousand."""


def as_data(args: list[str]) -> bool:
    words, options = split_args(args, "ceph")
    if any(option.name == "help" for option in options):
        return False
    if words[:2] == ["orch", "ls"]:
        # Without arguments it is a table that has no specifications in it.
        return len(args) > 2
    if words[:2] == ["config", "get"]:
        # Of one option it is the bare value, in any format.
        return len(words) < 4
    return words[0] == "config" and words[1:2] != [] and words[1] in AS_DATA


def check_args(args: list[str], tool: str = "ceph") -> None:
    if not args:
        raise UsageError("args is empty; give the command words, e.g. ['status']")
    if len(args) > MOST_ARGS:
        raise UsageError(f"too many arguments; at most {MOST_ARGS}")
    for arg in args:
        if not arg or len(arg) > 4096 or "\x00" in arg or "\n" in arg:
            raise UsageError("each argument must be a non-empty single line")
    if args[0] == tool:
        raise UsageError(f"leave out the leading '{tool}'")


def register(server: MCPServer, app: App) -> None:
    if not app.settings.admin:
        scope = "This server is read-only: commands that change the cluster are refused."
    elif app.settings.allow_destructive:
        scope = "This server is in admin mode, destructive commands included."
    else:
        scope = (
            "This server is in admin mode: commands that change the cluster are allowed, "
            "except destructive ones (deleting pools, purging OSDs, removing file "
            "systems, anything that needs a --yes-i-really flag)."
        )

    @app.tool(
        server,
        title="Run a ceph command",
        read_only=not app.settings.admin,
        destructive=app.settings.allow_destructive,
        note=scope,
    )
    async def ceph_command(
        ctx: Context,
        args: Annotated[
            list[str],
            Field(
                description="Command words without the leading 'ceph', one per element: "
                "['osd', 'pool', 'autoscale-status'], ['tell', 'osd.3', 'config', 'show'], "
                "['pg', '2.1f', 'query']. Options go last, as single --name=value tokens."
            ),
        ],
        format: Annotated[
            Literal["plain", "json"],
            Field(description="plain: the human-readable table or text. json: full detail."),
        ] = "plain",
        # Plain `str`, not `str | None`: the SDK decodes JSON-looking strings
        # for every other annotation, which would mangle a JSON document here.
        input: Annotated[
            str,
            Field(
                description="Text for commands that read a file with -i, e.g. a service "
                "spec for ['orch', 'apply']. It is passed on stdin; do not add -i yourself."
            ),
        ] = "",
        timeout: Annotated[
            float | None,
            Field(
                ge=1, le=900, description="Seconds to wait; default 30. Few calls may wait longer."
            ),
        ] = None,
    ) -> Any:
        """Run a `ceph` CLI command and return its output. Use this for anything
        the other tools do not cover, e.g. ['fs', 'status'], ['orch', 'ps'],
        ['osd', 'crush', 'rule', 'dump'], ['device', 'ls'], ['balancer', 'status'],
        ['osd', 'pool', 'autoscale-status'], ['tell', 'osd.3', 'bench'].

        Secrets in the output are masked. Settings and exported service
        specifications always come as data, whatever the format. Output is cut
        off when very long, so prefer the plain format and specific commands
        over full dumps.
        """
        check_args(args)
        verdict = await app.policy.check_ceph(args)
        argv = list(args)
        stdin = None
        if input:
            app.policy.require("write", "passing input to a command")
            if len(input) > MOST_INPUT:
                raise UsageError(f"input is too long; at most {MOST_INPUT} characters")
            argv += ["-i", "-"]
            stdin = input.encode()
        # Nothing is undone from these, so no secret has to be kept either.
        command = command_line(["ceph", *args])
        structured = not app.settings.allow_secrets and as_data(args)
        decode = format == "json" or structured
        try:
            result = await app.ceph.run(
                argv,
                fmt="json" if decode else None,
                timeout=timeout,
                input=stdin,
                asked=True,
            )
        except CephError as exc:
            if verdict.level != "read":
                await app.journal(
                    "ceph_command",
                    command[:200],
                    commands=[command],
                    outcome=f"failed: {exc}",
                    client=guard.client_name(ctx),
                )
            raise
        if verdict.level != "read":
            # A change made by hand: on record, but with nothing known to undo it.
            await app.journal(
                "ceph_command", command[:200], commands=[command], client=guard.client_name(ctx)
            )
        out = result.stdout.strip()
        if decode and out:
            # Returned as data, so that secrets are masked by field as well.
            try:
                data = await decoded(out)
            except ValueError:
                if structured:
                    raise CephError(
                        f"the output of `{command}` could not be read as JSON"
                        f"{' (it is too long)' if result.truncated else ''}, so what is secret in "
                        "it can't be told apart and it is withheld. Ask for less, e.g. one "
                        "option with ['config', 'get', <who>, <option>]."
                    ) from None
            else:
                rows = isinstance(data, list) and all(isinstance(row, dict) for row in data)
                return table(data) if format == "plain" and rows else data
        notes = result.stderr.strip()
        if out and notes:
            return f"{out}\n[stderr] {notes[-2000:]}"
        return out or notes or "(no output; the command succeeded)"
