"""The single bridge between the voice layer and your bot system.

The voice agent knows nothing about the bot's internals. It calls ``BotBackend.ask`` and
that is all, so either side can be replaced without touching the other. Swap ``HttpBackend`` for
an MCP client or an in-process call by implementing the same one-method protocol.

HTTP contract (kept deliberately tiny)::

    POST <url>   {"request": "...", "session_id": "..."}
    200          {"reply": "text to speak"}
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import aiohttp

log = logging.getLogger("cadence.backend")


class BackendError(Exception):
    """The bot system could not produce a usable reply."""


class BotBackend(Protocol):
    async def ask(self, request: str, *, session_id: str) -> str: ...


class EchoBackend:
    """A stand-in for local development: returns the request as JSON, in no human language."""

    async def ask(self, request: str, *, session_id: str) -> str:
        return json.dumps({"echo": request}, ensure_ascii=False)


class _Retryable(Exception):
    pass


class HttpBackend:
    """JSON-over-HTTP backend with a shared connection pool, a timeout and bounded retries.

    Server errors (5xx), timeouts and connection failures are retried with exponential backoff;
    client errors (4xx) and malformed replies are not, because retrying cannot fix them.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout_s: float = 8.0,
        retries: int = 1,
        backoff_s: float = 0.2,
    ) -> None:
        self._url = url
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._retries = retries
        self._backoff_s = backoff_s
        self._http: aiohttp.ClientSession | None = None

    async def ask(self, request: str, *, session_id: str) -> str:
        payload = {"request": request, "session_id": session_id}
        failure: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                return await self._post(payload)
            except (TimeoutError, aiohttp.ClientError, _Retryable) as exc:
                failure = exc
                log.warning("bot backend attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if attempt < self._retries:
                    await asyncio.sleep(self._backoff_s * 2**attempt)
        raise BackendError(f"bot backend unreachable: {type(failure).__name__}") from failure

    async def _post(self, payload: Mapping[str, str]) -> str:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=self._timeout, headers=self._headers)
        async with self._http.post(self._url, json=payload) as response:
            if response.status >= 500:
                raise _Retryable(f"HTTP {response.status}")
            if response.status >= 400:
                raise BackendError(f"bot backend rejected the request: HTTP {response.status}")
            try:
                data: Any = await response.json()
            except (ValueError, aiohttp.ContentTypeError) as exc:
                raise BackendError("bot backend sent a body that is not JSON") from exc
        reply = data.get("reply") if isinstance(data, dict) else None
        if not isinstance(reply, str) or not reply.strip():
            raise BackendError('bot backend reply lacks a non-empty "reply" string')
        return reply

    async def aclose(self) -> None:
        if self._http is not None and not self._http.closed:
            await self._http.close()


async def ask_with_slow_callback(
    backend: BotBackend,
    request: str,
    *,
    session_id: str,
    slow_after_s: float,
    on_slow: Callable[[], object],
) -> str:
    """Ask the backend; if it is still working after ``slow_after_s``, call ``on_slow`` once.

    ``on_slow`` is where the agent says "let me check". Because it fires only when the call is
    actually slow, fast answers are never delayed by a pointless filler. A failing ``on_slow``
    (for example a session that is closing) is logged and never costs the answer; the backend
    call is cancelled whenever this coroutine leaves without its result.
    """
    task = asyncio.ensure_future(backend.ask(request, session_id=session_id))
    try:
        done, _ = await asyncio.wait({task}, timeout=slow_after_s)
        if not done:
            try:
                on_slow()
            except Exception:
                log.exception("slow-call callback failed; still waiting for the bot system")
        return await task
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task


def backend_from_env(environ: Mapping[str, str]) -> BotBackend:
    """``BOT_API_URL`` (and optional ``BOT_API_TOKEN``) select the HTTP backend; else Echo."""
    url = environ.get("BOT_API_URL")
    if not url:
        log.warning("BOT_API_URL is not set: using the echo backend, no bot system is connected")
        return EchoBackend()
    return HttpBackend(url, token=environ.get("BOT_API_TOKEN") or None)
