"""Regular expressions from a client, without those that never end.

Python tries every way in which a pattern could fit before it says no, and
nothing can interrupt it: all other calls wait. `(\\w+\\s?)*!` takes seconds on a
line and years on a paragraph. So the number of ways is worked out from how the
pattern is built, before it is used, and one that has too many is refused. What
people look for in metric names has few: words, `.*`, sets, alternatives.
"""

from __future__ import annotations

import math
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    try:
        from re import _constants as sre  # type: ignore[attr-defined]
        from re import _parser as parser
    except ImportError:  # Python 3.10
        import sre_constants as sre  # type: ignore[no-redef]
        import sre_parse as parser  # type: ignore[no-redef]

MOST_CHARS = 300
TEXT = 150
"""Characters that a pattern has to be harmless for. Names are shorter; of help
texts, which say at their beginning what they are about, no more is searched."""
MOST_STEPS = 5e7
"""Steps for one text, at worst. That is less than a second, and most often a tenth."""
SECONDS = 0.5
"""For all the texts of one call together."""
FEW = 20
"""A repeat with fewer than so many choices counts as those, one with more as open."""

MANY = 1e30

REWRITE = (
    "Use words, `.`, sets like [a-z0-9], alternatives (a|b), and a few `.*`: "
    "'bluestore.*commit', 'ceph_pg_(degraded|undersized)'"
)


class PatternError(ValueError):
    """The pattern is invalid or would take too long. Shown to the model."""


def _refuse(what: str, why: str) -> PatternError:
    return PatternError(f"{what}: {why}. {REWRITE}.")


def _ways(items: Any) -> tuple[float, int]:
    """In how many ways a part of a pattern can fit at one place, at most: a
    number, and how many repeats without a limit come on top."""
    ways, open_ = 1.0, 0
    for op, value in items:
        if op in (sre.LITERAL, sre.NOT_LITERAL, sre.ANY, sre.IN, sre.AT):
            continue
        if op is sre.SUBPATTERN:
            more = _ways(value[-1])
        elif op is sre.BRANCH:
            each = [_ways(branch) for branch in value[1]]
            more = sum(w for w, _ in each), max(o for _, o in each)
        elif op in (sre.MAX_REPEAT, sre.MIN_REPEAT):
            more = _repeat(*value)
        else:
            raise PatternError("it looks ahead, behind or back, which this server doesn't do")
        ways, open_ = min(MANY, ways * more[0]), open_ + more[1]
    return ways, open_


def _repeat(least: int, most: int, items: Any) -> tuple[float, int]:
    inner = list(items)
    while len(inner) == 1 and inner[0][0] is sre.SUBPATTERN:
        inner = list(inner[0][1][-1])
    if len(inner) == 1 and inner[0][0] in (sre.LITERAL, sre.NOT_LITERAL, sre.ANY, sre.IN):
        return (most - least + 1.0, 0) if most - least < FEW else (1.0, 1)
    if most > FEW:
        raise PatternError("it repeats a group, as (ab)* does, and only a character or a set may")
    ways, open_ = _ways(inner)
    # As often as it may come, each time in any of its ways.
    total, times = 0.0, 1.0
    for n in range(most + 1):
        total += times if n >= least else 0
        times = min(MANY, times * ways)
    return min(MANY, total), open_ * most


def _divided(chars: int, places: int) -> float:
    """In how many ways a text can be divided at so many places."""
    return float(min(int(MANY), math.comb(chars + places, places)))


@dataclass
class Budget:
    """The seconds that the patterns of one call have together."""

    left: float = field(default_factory=lambda: SECONDS)


class Pattern:
    """A pattern that was found to be harmless. For one call: it counts its time.

    It fits a whole text, or with `search` somewhere in one."""

    def __init__(
        self,
        pattern: str,
        what: str = "the pattern",
        *,
        search: bool = False,
        ignore_case: bool = False,
        budget: Budget | None = None,
    ):
        self._what, self._search = what, search
        if len(pattern) > MOST_CHARS:
            raise _refuse(what, f"it has more than {MOST_CHARS} characters")
        # As in Prometheus a `.` fits a line break as well, which a label may have.
        flags = re.DOTALL | (re.IGNORECASE if ignore_case else 0)
        try:
            self._compiled = re.compile(pattern, flags)
            if search:
                # A search begins anywhere: what stands for anything in front adds only work.
                self._compiled = re.compile(re.sub(r"^(?:\.\*(?![?+*{]))+", "", pattern), flags)
            items = list(parser.parse(self._compiled.pattern, flags))
        except (re.error, OverflowError, RecursionError) as exc:
            raise PatternError(f"{what} is not a valid regular expression: {exc}") from None
        if items and items[-1][0] in (sre.MAX_REPEAT, sre.MIN_REPEAT):
            least, most, inner = items[-1][1]
            if least == 0 and most is sre.MAXREPEAT and list(inner) == [(sre.ANY, None)]:
                # `.*` at the end always fits.
                items.pop()
        try:
            self._ways, open_ = _ways(items)
        except PatternError as exc:
            raise _refuse(what, str(exc)) from None
        # A search begins at every place, too.
        self._places = open_ + search
        if self._ways * _divided(TEXT, self._places) > MOST_STEPS:
            raise _refuse(what, "it has too many repeats to try them all, one after the other")
        self._seen: dict[str, bool] = {}
        self._budget = budget or Budget()

    def fits(self, text: str) -> bool:
        known = self._seen.get(text)
        if known is not None:
            return known
        if self._budget.left <= 0:
            raise _refuse(self._what, f"it took more than {SECONDS:g} seconds")
        if self._search:
            text_ = text[:TEXT]
        elif self._ways * _divided(len(text), self._places) > 2 * MOST_STEPS:
            raise _refuse(self._what, f"it has too many repeats for {len(text)} characters")
        else:
            text_ = text
        started = time.perf_counter()
        found = (self._compiled.search if self._search else self._compiled.fullmatch)(text_)
        self._budget.left -= time.perf_counter() - started
        self._seen[text] = found is not None
        return found is not None
