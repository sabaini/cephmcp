"""HTTP to exporters and Prometheus: what may come back, and how long it may take."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import httpx2
import pytest

from cephmcp import http
from cephmcp.config import Settings
from cephmcp.http import Http, HttpError

pytestmark = pytest.mark.anyio
URL = "http://10.0.0.1:9283/metrics"


def answering(handler: Callable[[httpx2.Request], Any], **settings: Any) -> Http:
    return Http(Settings(**settings), httpx2.MockTransport(handler))


async def test_an_answer() -> None:
    client = answering(lambda r: httpx2.Response(200, text="é", headers={"x-other": "1"}))
    response = await client.request("GET", URL)
    assert (response.status_code, response.text) == (200, "é")
    await client.aclose()
    assert await client.get_text(URL) == "é", "and again once it was closed"
    await client.aclose()


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (httpx2.Response(503, text="no"), f"{URL} returned HTTP 503"),
        (httpx2.ConnectError("refused"), f"cannot reach {URL}: refused"),
        (httpx2.ConnectTimeout(""), f"timed out connecting to {URL}"),
        (httpx2.ReadTimeout(""), f"timed out waiting for the answer of {URL}"),
        (httpx2.RemoteProtocolError(""), f"cannot reach {URL}: RemoteProtocolError"),
    ],
)
async def test_no_answer(answer: httpx2.Response | Exception, message: str) -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(HttpError) as caught:
        await answering(handle).get_text(URL)
    assert str(caught.value) == message


async def test_a_redirect_is_reported_not_followed() -> None:
    asked = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        asked.append(str(request.url))
        return httpx2.Response(302, headers={"location": "http://169.254.169.254/latest"})

    with pytest.raises(HttpError, match=r"redirects to 'http://169.254.169.254/latest'"):
        await answering(handle).get_text(URL)
    assert asked == [URL]


async def test_an_answer_that_breaks_off() -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b"ceph_x 1\n"
        raise httpx2.ReadError("reset by peer")

    with pytest.raises(HttpError, match=r"cannot reach .*: reset by peer"):
        await answering(lambda r: httpx2.Response(200, content=body())).get_text(URL)


async def test_one_that_never_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every part arrives in time, but the parts don't end."""
    given = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal given
        while True:
            given += 1
            yield b"x" * 100
            await anyio.sleep(0.01)

    client = answering(lambda r: httpx2.Response(200, content=body()), http_timeout=0.1)
    with anyio.fail_after(10):
        with pytest.raises(HttpError, match="timed out waiting for the answer"):
            await client.get_text(URL)
        with pytest.raises(HttpError, match=r"more than 1000 B; ask for less"):
            await client.request("GET", URL, most=1000)
        given = 0
        assert await client.get_text(URL, upto=250) == "x" * 250
        assert given == 3, "what isn't wanted isn't waited for"


async def test_as_much_as_is_allowed() -> None:
    client = answering(lambda r: httpx2.Response(200, content=b"x" * 1000))
    assert len((await client.request("GET", URL, most=1000)).content) == 1000
    with pytest.raises(HttpError, match="more than 999 B"):
        await client.request("GET", URL, most=999)
    assert http.MOST_BYTES >= 64 << 20


async def test_a_proxy_of_the_site_is_not_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:3128")
    client = Http(Settings())
    assert not client._get_client()._trust_env
    await client.aclose()
