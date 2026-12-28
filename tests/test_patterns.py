"""Patterns of a client: what people look for works, what would never end is refused."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

import pytest
from conftest import FakeEndpoints, Harness

from cephmcp import patterns
from cephmcp.patterns import Pattern, PatternError

USUAL = [
    "latency",
    "ceph_pool_",
    "bluestore.*commit",
    ".*latency.*commit.*",
    ".*osd.*op.*w.*",
    "osd.*(commit|apply).*latency.*ms",
    "ceph_(osd|pg|pool)_(degraded|undersized|op)_.*",
    "ceph_osd_op_(r|w|rw)_latency_(sum|count)",
    r"osd\.(1|2)",
    r"osd\.\d+",
    "osd.[0-9]+",
    "^osd.*latency$",
    r"(\d{1,3}\.){3}\d{1,3}(:\d+)?",
    "(?i)LATENCY",
    "",
]
ENDLESS = [
    r"(\w+\s?)*!",
    "(a+)+!",
    "(a|aa)+!",
    "(a*)*!",
    "((a|b)*c?)*!",
    "a*a*a*a*a*!",
    "a?" * 30 + "a" * 30,
    "(a|aa)" * 40 + "!",
    "((a?){20}){20}!",
    "(.*a){12}",
    "(.*a){1,20}!",
    "((.*)*)*",
]


@pytest.mark.parametrize("search", [True, False])
@pytest.mark.parametrize("pattern", USUAL)
def test_what_people_look_for(pattern: str, search: bool) -> None:
    mine = Pattern(pattern, search=search)
    plain = re.compile(pattern)
    for text in (
        "ceph_osd_op_w_latency_sum",
        "osd.12",
        "ceph_bluestore_commit_lat",
        "",
        "10.0.0.1:9283",
        "osd commit latency in ms",
        "ceph_pool_wr",
        "LATENCY",
    ):
        assert mine.fits(text) == bool(plain.search(text) if search else plain.fullmatch(text))


@pytest.mark.parametrize("search", [True, False])
@pytest.mark.parametrize("pattern", ENDLESS)
def test_what_would_never_end(pattern: str, search: bool) -> None:
    with pytest.raises(PatternError, match="Use words"):
        Pattern(pattern, "the metric name", search=search)


@pytest.mark.parametrize(
    "pattern", ["(?=a)b", "(?<!a)b", r"(a)\1", "(?(1)a|b)(c)", "(", "a**", "[", "a" * 301]
)
def test_what_else_is_refused(pattern: str) -> None:
    with pytest.raises(PatternError):
        Pattern(pattern)


@pytest.mark.parametrize(
    ("pattern", "search"),
    [
        (".*a.*a.*a!", False),
        ("a*a*a*!", True),
        (".{0,19}" * 5 + "!", False),
        ("(a|aa)" * 25 + "!", False),
        ("((a|aa){4}){4}!", True),
        ("(a?){20}a!", False),
        ("(a*|a){2}!", True),
        ("a*(a|aa)a*a*!", True),
    ],
)
def test_the_worst_that_passes_is_over_soon(pattern: str, search: bool) -> None:
    mine = Pattern(pattern, search=search)
    started = time.perf_counter()
    assert not mine.fits("a" * patterns.TEXT)
    assert time.perf_counter() - started < 3, "less than one, on a machine that is not busy"


def test_all_texts_together(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(patterns, "SECONDS", 0.0)
    mine = Pattern("a.*b")
    with pytest.raises(PatternError, match="took more than"):
        mine.fits("ab")


def test_all_patterns_of_a_call_together() -> None:
    shared = patterns.Budget()
    first, second = Pattern("a.*b", budget=shared), Pattern("b.*c", budget=shared)
    assert first.fits("ab")
    shared.left = 0
    with pytest.raises(PatternError, match="took more than"):
        second.fits("bc")


def test_a_line_break_is_a_character_like_others() -> None:
    # Of `(a|aa)+.*` the end takes what comes, so that nothing is tried twice: only
    # as long as a dot fits everything.
    assert Pattern("a.*").fits("a\nb") and Pattern("a.b", search=True).fits("xa\nb")


def test_long_texts() -> None:
    assert Pattern("x.*").fits("x" * 100_000)
    assert not Pattern("y", search=True).fits("x" * patterns.TEXT + "y"), "only its beginning"
    with pytest.raises(PatternError, match="too many repeats for"):
        Pattern("a*a*a*!").fits("a" * 5000)


@pytest.mark.anyio
async def test_every_tool_that_takes_one(
    harness: Callable[..., Harness], net: FakeEndpoints
) -> None:
    endless = r"(\w+\s?)*!"
    async with harness() as h:
        for tool, arguments in (
            ("metrics_search", {"pattern": endless}),
            ("metrics_query", {"metric": endless}),
            ("metrics_query", {"metric": "ceph_osd_up", "labels": {"ceph_daemon": endless}}),
            ("metrics_rate", {"metric": endless}),
            ("metrics_rate", {"metric": "ceph_osd_op_w", "labels": {"ceph_daemon": endless}}),
            ("daemon_perf", {"daemon": "osd.0", "match": endless}),
        ):
            started = time.perf_counter()
            assert "it repeats a group" in await h.error(tool, **arguments)
            assert time.perf_counter() - started < 5
