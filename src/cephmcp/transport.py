"""How a command reaches the program: through how many shells.

`--ceph-cmd` may put anything before `ceph`. Most programs pass their arguments
on as they are (sudo, lxc exec, kubectl exec). ssh doesn't: it joins them to one
string, and a shell at the other end takes that apart again. What a client says
must not be code there, so each argument is quoted, once for every such shell.

Which programs do what can't be seen from outside. So the prefix is read
program by program, and where one isn't known, nobody claims to know: then only
arguments pass that mean the same with and without a shell.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass

TOOLS = frozenset(["ceph", "microceph", "microceph.ceph"])


@dataclass(frozen=True)
class _Program:
    values: frozenset[str] = frozenset()
    """Its options that take the next word as their value."""
    words: int = 0
    """Words of its own (a host, a duration) before the program it starts."""
    verb: str = ""
    """What it has to be told to do: `exec`, say."""
    shells: int = 0
    never: re.Pattern[str] | None = None
    """Options with which it does something else than said here."""

    def takes(self, option: str) -> int:
        """How many words an option is, with its value."""
        if option in self.values:
            return 2
        if re.fullmatch(r"-\w{2,}", option) and option[:2] not in self.values:
            # Several in one, of which the last may take a value: -itu root.
            return 2 if f"-{option[-1]}" in self.values else 1
        return 1


def _program(
    values: str = "", words: int = 0, verb: str = "", shells: int = 0, never: str = ""
) -> _Program:
    options = re.compile(never) if never else None
    return _Program(frozenset(values.split()), words, verb, shells, options)


_LXC = _program("--project --user --group --cwd --env --mode", 1, "exec")
_CONTAINER = _program(
    "-e --env --env-file -u --user -w --workdir --detach-keys -H --host -c --context", 1, "exec"
)
_POD = _program("-n --namespace -c --container --context --kubeconfig --cluster", 1, "exec")
_PROGRAMS = {
    "ssh": _program(
        "-B -b -c -D -E -e -F -I -i -J -L -l -m -O -o -P -p -Q -R -S -W -w", 1, shells=1
    ),
    "sudo": _program(
        "-u --user -g --group -h --host -p --prompt -C -r -t -T -U -D -R",
        # A shell of its own, which takes `$` in an argument for a variable.
        never=r"-[A-Za-z]*[is][A-Za-z]*|--shell|--login",
    ),
    "env": _program("-u --unset -C --chdir"),
    "timeout": _program("-s --signal -k --kill-after", 1),
    "nice": _program("-n --adjustment"),
    "ionice": _program("-c --class -n --classdata"),
    "nohup": _program(),
    "sshpass": _program("-f -d -p -P"),
    "lxc": _LXC,
    "incus": _LXC,
    "docker": _CONTAINER,
    "podman": _CONTAINER,
    "nerdctl": _CONTAINER,
    "kubectl": _POD,
    "oc": _POD,
    "cephadm": _program(
        "--image --fsid --config -c --keyring -k --name -n --mount -v --env -e --data-dir",
        verb="shell",
    ),
}
_ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")


def shells(prefix: Sequence[str]) -> int | None:
    """How many shells read what is appended to this command prefix. None if
    there is a program in it that isn't known here."""
    count = at = 0
    while at < len(prefix):
        name = os.path.basename(prefix[at])
        if name in TOOLS:
            return count
        program = _PROGRAMS.get(name)
        if program is None:
            return None
        count += program.shells
        at += 1
        words, verb = program.words, program.verb
        while at < len(prefix):
            word = prefix[at]
            if word == "--" and not verb:
                # No options from here on: what words it still takes, then the program.
                at, words = at + 1 + words, 0
                break
            if word.startswith("-") and word != "--":
                if program.never and program.never.fullmatch(word):
                    return None
                at += program.takes(word)
            elif verb:
                if word != verb:
                    return None
                verb, at = "", at + 1
            elif words:
                words, at = words - 1, at + 1
            elif name in ("env", "sudo") and _ASSIGNMENT.match(word):
                at += 1
            else:
                break
        if verb or words:
            return None
    return None


def quoted(args: Sequence[str], through: int | None) -> list[str]:
    """The arguments as they have to be appended to arrive as they are. Raises
    ValueError, with the argument, for one that may not arrive as it is."""
    out = []
    for arg in args:
        if through is None and shlex.quote(arg) != arg:
            raise ValueError(arg)
        for _ in range(through or 0):
            arg = shlex.quote(arg)
        out.append(arg)
    return out
