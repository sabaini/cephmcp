"""HTTP access to metric endpoints (exporters and the Prometheus API)."""

from __future__ import annotations

from typing import Any

import anyio
import httpx2

from .config import Settings
from .render import fmt_bytes

MOST_BYTES = 256 << 20
"""An exporter of a thousand OSDs gives some tens of MiB."""
IN_ALL = 4
"""An answer may take this many times the timeout, which is for each part of it."""


class HttpError(Exception):
    """An HTTP request failed. The message is safe to show to the model."""


class Http:
    """A shared async HTTP client.

    Proxy settings from the environment are ignored on purpose: exporters and
    Prometheus live on the cluster network, which a site proxy cannot reach.
    Redirects are not followed: whoever answers on a port would else decide
    what this host connects to.
    """

    def __init__(self, settings: Settings, transport: httpx2.AsyncBaseTransport | None = None):
        self._settings = settings
        self._transport = transport
        self._client: httpx2.AsyncClient | None = None

    def _get_client(self) -> httpx2.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx2.AsyncClient(
                verify=self._settings.tls_verify,
                timeout=self._settings.http_timeout,
                trust_env=False,
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def request(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        auth: tuple[str, str] | None = None,
        timeout: float | None = None,
        most: int = MOST_BYTES,
        upto: int | None = None,
    ) -> httpx2.Response:
        """The answer, read whole, or with `upto` only that many bytes of it. One
        of more than `most` bytes is given up on: a query may match everything
        there is."""
        body = bytearray()
        timeout = timeout if timeout is not None else self._settings.http_timeout
        try:
            with anyio.fail_after(IN_ALL * timeout):
                async with self._get_client().stream(
                    method, url, params=params, data=data, auth=auth, timeout=timeout
                ) as response:
                    async for chunk in response.aiter_bytes():
                        if upto is not None and len(body) + len(chunk) >= upto:
                            body += chunk[: upto - len(body)]
                            break
                        if len(body) + len(chunk) > most:
                            raise HttpError(
                                f"{url} answered with more than {fmt_bytes(most)}; ask for less"
                            )
                        body += chunk
        except httpx2.ConnectTimeout:
            raise HttpError(f"timed out connecting to {url}") from None
        except (httpx2.TimeoutException, TimeoutError):
            raise HttpError(f"timed out waiting for the answer of {url}") from None
        except httpx2.HTTPError as exc:
            raise HttpError(f"cannot reach {url}: {str(exc) or type(exc).__name__}") from None
        if response.is_redirect:
            where = response.headers.get("location", "")[:200]
            raise HttpError(f"{url} redirects to {where!r}; if that is right, configure it instead")
        kind = response.headers.get("content-type", "")
        return httpx2.Response(
            response.status_code, headers={"content-type": kind}, content=bytes(body)
        )

    async def get_text(
        self, url: str, *, timeout: float | None = None, upto: int | None = None
    ) -> str:
        response = await self.request("GET", url, timeout=timeout, upto=upto)
        if response.status_code != 200:
            raise HttpError(f"{url} returned HTTP {response.status_code}")
        return response.text
