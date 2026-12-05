"""The local voice server: one page, one WebSocket, everything on this machine.

``build_app`` wires a connection to a ``Session``. Who may open the WebSocket:

- a page of this server when it is reached on a loopback name (``127.0.0.1``, ``localhost``,
  ``[::1]``); a page served under any other name must be listed, so a DNS-rebinding page that
  only claims the same host name gets nothing;
- a page of an origin the host lists exactly (``allowed_origins``), which may also load the
  client's scripts and sounds (CORS on ``/static``);
- a client without an ``Origin`` (a script, a benchmark) only from this machine;
- and then only if the host's ``authorize(request)`` says yes, when it gives one;
- and, when the host gives ``authenticate``, only if that check accepts the socket's first
  text frame. The frame is consumed there: it is not audio and not a control message. A
  missing frame, a binary frame, a refusal or a raised error closes the socket with 1008
  and the voice pipeline does not start.

Otherwise any website you visit, or anyone who can reach the port, could listen through your
microphone, make your Mac speak, spend the model key or call the host's work.
"""

from __future__ import annotations

import inspect
import ipaddress
import logging
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from aiohttp import WSCloseCode, WSMsgType, web

from . import protocol
from .vad import SpeechDetector

log = logging.getLogger("cadence.local")

STATIC = Path(__file__).parent / "static"


class VoiceConnection(Protocol):
    """What the server needs of one connection: a bare ``Session`` or a whole ``Conversation``."""

    async def feed_mic(self, pcm: bytes) -> None: ...

    async def say(self, text: str) -> int: ...

    async def aclose(self) -> None: ...


#: Builds the connection of a new WebSocket. Keeping this a parameter lets the tests, the
#: benchmarks and the real engines share the server. If the connection has an async ``start``
#: it is awaited right after the hello.
SessionFactory = Callable[[web.WebSocketResponse], VoiceConnection]

#: The host's own check of a WebSocket request (a session cookie, a token in the query), sync or
#: async; False refuses it with 401.
Authorize = Callable[[web.Request], bool | Awaitable[bool]]

#: Seconds to wait for the first text frame when ``authenticate`` is set. The ticket's whole
#: life is often 30 s (Dot); five is long enough to send it and short enough to drop a socket
#: that never does.
AUTH_TIMEOUT_S = 5.0

#: ``authenticate(first_message) -> bool``, sync or async. Only ``True`` accepts. The text is
#: the socket's first frame (a one-time ticket); it must not have travelled in the URL.
Authenticate = Callable[[str], bool | Awaitable[bool]]

LOOPBACK_NAMES = frozenset({"localhost"})


def is_loopback(name: str | None) -> bool:
    if not name:
        return False
    if name.lower() in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(name.strip("[]")).is_loopback
    except ValueError:
        return False


def normalize_origin(origin: str) -> str:
    return origin.strip().rstrip("/").lower()


def origin_allowed(
    origin: str | None, host: str, allowed: Iterable[str] = (), *, remote: str | None = None
) -> bool:
    """See the module's docstring. ``allowed`` holds normalized origins (``normalize_origin``),
    ``remote`` is the peer's address."""
    if origin is None:
        return is_loopback(remote)
    if normalize_origin(origin) in set(allowed):
        return True
    parsed = urlparse(origin)
    own = parsed.scheme in ("http", "https") and parsed.netloc.lower() == host.lower()
    return own and is_loopback(parsed.hostname)


def default_detector() -> SpeechDetector:
    # A turn ends after 0.45 s of silence. 0.2 s (the first version) won the 300 ms race to a
    # first sound but cut people up mid-sentence: natural pauses are 0.3 to 0.5 s ("Hayat nasıl
    # gidiyor bugün ... nelerden bahsedeceksin"). The reply is prepared from the first 0.16 s
    # of quiet on (``Conversation``) and only spoken once the turn is over, so the long wait
    # costs little: the answer starts when the model is ready, not 0.45 s later.
    return SpeechDetector(end_s=0.45)


async def _refuse(ws: web.WebSocketResponse, reason: str) -> None:
    """Close with 1008. ``reason`` is a fixed phrase: the ticket is never logged or echoed."""
    log.warning("voice session refused: %s", reason)
    await ws.close(code=WSCloseCode.POLICY_VIOLATION, message=reason.encode())


async def authenticate_connection(
    ws: web.WebSocketResponse,
    authenticate: Authenticate,
    *,
    auth_timeout: float = AUTH_TIMEOUT_S,
) -> bool:
    """Read the first frame and accept the socket only when ``authenticate`` returns ``True``.

    The frame is consumed here. A host with its own transport calls this before
    ``conversation()`` and does not pass the frame to ``feed_mic`` or ``handle_control``.
    A timeout, a non-text frame, a false verdict or a raised error closes with 1008 and
    returns False: the caller must not start the voice pipeline.
    """
    try:
        message = await ws.receive(auth_timeout)
    except TimeoutError:
        await _refuse(ws, "authentication timed out")
        return False
    if message.type is not WSMsgType.TEXT or not isinstance(message.data, str):
        # The client went away, or it sent audio first. Either way this frame is not a ticket
        # and must not reach the session.
        if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED):
            await ws.close()  # no-op when the peer's close already completed
            return False
        await _refuse(ws, "expected a text ticket")
        return False
    try:
        verdict = authenticate(message.data)
        if inspect.isawaitable(verdict):
            verdict = await verdict
    except Exception as error:
        await _refuse(ws, f"authentication failed ({type(error).__name__})")
        return False
    if verdict is not True:
        await _refuse(ws, "unauthorized")
        return False
    return True


def build_app(
    factory: SessionFactory,
    *,
    test_controls: bool = False,
    allowed_origins: Iterable[str] = (),
    authorize: Authorize | None = None,
    authenticate: Authenticate | None = None,
    auth_timeout: float = AUTH_TIMEOUT_S,
) -> web.Application:
    origins = frozenset(normalize_origin(origin) for origin in allowed_origins)

    async def index(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def websocket(request: web.Request) -> web.StreamResponse:
        if not origin_allowed(
            request.headers.get("Origin"), request.host, origins, remote=request.remote
        ):
            raise web.HTTPForbidden(text="cross-origin WebSocket refused")
        if authorize is not None:
            verdict = authorize(request)
            if inspect.isawaitable(verdict):
                verdict = await verdict
            if not verdict:
                raise web.HTTPUnauthorized(text="not authorized")
        ws = web.WebSocketResponse(max_msg_size=1 << 20)
        await ws.prepare(request)
        ws["voice"] = request.query.get("voice")  # the page's pick; the factory may honour it
        # The ticket is the first frame, before the session exists: a refusal never starts it,
        # and the frame cannot be read later as audio or as a control message.
        if authenticate is not None and not await authenticate_connection(
            ws, authenticate, auth_timeout=auth_timeout
        ):
            return ws
        session = factory(ws)
        await ws.send_str(protocol.hello())
        try:
            start = getattr(session, "start", None)
            if start is not None:
                await start()
            async for message in ws:
                if message.type == WSMsgType.BINARY:
                    await session.feed_mic(message.data)
                elif message.type == WSMsgType.TEXT:
                    await handle_control(session, message.data, test_controls=test_controls)
        finally:
            await session.aclose()
        return ws

    async def cors(request: web.Request, response: web.StreamResponse) -> None:
        # Another site's page loads the client, its worklets and its sounds from here.
        origin = request.headers.get("Origin")
        if origin and normalize_origin(origin) in origins and "/static/" in request.path:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"

    app = web.Application()
    app.on_response_prepare.append(cors)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/ws", websocket)
    app.router.add_static("/static", STATIC)
    return app


async def handle_control(session: VoiceConnection, text: str, *, test_controls: bool) -> None:
    try:
        message = protocol.decode(text)
    except ValueError:
        log.warning("ignored a malformed control message")
        return
    kind = message["type"]
    if kind == "say" and test_controls:  # only for benchmarks and tests: never on by default
        await session.say(str(message.get("text", "")))
    elif kind == "played":
        note = getattr(session, "note_played", None)
        if note is not None:
            note(message)
    elif kind != "hello":
        log.debug("ignored control message %r", kind)
