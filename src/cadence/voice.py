"""Put a human-feeling voice on any project: one class on the server, one script in the page.

    from cadence import VoiceAgent
    from cadence.locales import voice_en           # or voice_tr, or a LiveCopy of your own

    VoiceAgent.local(voice_en.COPY).run(port=8780)  # free, on this Mac: http://127.0.0.1:8780

    async def work(request: str) -> str:            # your app does the real work
        return await my_app.answer(request)

    VoiceAgent(voice_en.COPY, work=work).run(port=8780)   # Gemini Live (a key; audio to Google)

``VoiceAgent.local`` needs no key and sends nothing anywhere (Apple silicon: Apple dictation,
Gemma 3 4B on MLX, Pocket TTS; ``cadence.local.agent``). ``VoiceAgent(...)``, also spelled
``VoiceAgent.gemini(...)``, is Gemini Live. Both serve the same page and protocol. Inside an
aiohttp app you already have: ``agent.mount(app, "/voice")``, and in your own page
``<script src="/voice/static/cadence-voice.js">`` (docs/INTEGRATION.md).

What it brings, measured in docs/LOCAL_VOICE.md: Gemini Live speech to speech; a local speech
gate (Silero) so coughs and clicks do not cut the voice; Smart Turn so a pause to think is not
taken for the end of a turn; a soft hand-over when the user cuts in and a seamless resume when it
was only a "hı hı"; listening sounds within a quarter second; short progress lines instead of
silence while ``work`` runs; and keeping out of talk that is not for it.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import webbrowser
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from aiohttp import web

from .local import addressee, turn_end
from .local.gemini_live import (
    DEFAULT_MODEL,
    DEFAULT_VOICES,
    GeminiLiveConversation,
    StatusSink,
    WorkHandler,
    load_turn_judge,
)
from .local.server import AUTH_TIMEOUT_S, Authenticate, Authorize, SessionFactory, build_app
from .locales.live import LiveCopy

if TYPE_CHECKING:
    from .local.agent import LocalVoiceAgent

log = logging.getLogger("cadence.voice")

#: ``async def work(request) -> str``, or ``async def work(request, on_status) -> str`` to tell
#: the user what is going on while it runs (``await on_status("reading the inbox")``).
Work = Callable[[str], Awaitable[str]] | WorkHandler


def as_handler(work: Work) -> WorkHandler:
    """Both shapes as the bridge's ``(request, on_status)`` call. A second positional parameter
    is taken for ``on_status`` when it is named so or has no default; ``work(request, user=None)``
    is the simple shape."""
    try:
        parameters = list(inspect.signature(work).parameters.values())
    except (TypeError, ValueError):  # a builtin or a C callable: assume the simple shape
        parameters = []
    positional = [
        p
        for p in parameters
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    second = positional[1] if len(positional) > 1 else None
    if second is not None and (second.name == "on_status" or second.default is second.empty):
        return work  # type: ignore[return-value]

    simple: Callable[[str], Awaitable[str]] = work  # type: ignore[assignment]

    async def handler(request: str, _: StatusSink | None = None) -> str:
        return await simple(request)

    return handler


def serve_app(
    factory: SessionFactory,
    load: Callable[[], Awaitable[None]],
    close: Callable[[], Awaitable[None]],
    *,
    test_controls: bool,
    allowed_origins: tuple[str, ...],
    authorize: Authorize | None,
    authenticate: Authenticate | None,
    auth_timeout: float,
) -> web.Application:
    """The page, the client and the session socket, with ``load`` at startup and ``close`` at
    cleanup: what every engine's ``app()`` is."""

    async def on_startup(_: web.Application) -> None:
        await load()

    async def on_cleanup(_: web.Application) -> None:
        await close()

    app = build_app(
        factory,
        test_controls=test_controls,
        allowed_origins=allowed_origins,
        authorize=authorize,
        authenticate=authenticate,
        auth_timeout=auth_timeout,
    )
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def mount_app(parent: web.Application, prefix: str, app: web.Application) -> None:
    """Serve ``app`` under ``prefix`` of an aiohttp app that already runs."""
    prefix = "/" + prefix.strip("/")

    async def to_folder(_: web.Request) -> web.StreamResponse:
        raise web.HTTPFound(prefix + "/")  # the page's relative links need the slash

    parent.router.add_get(prefix, to_folder)
    parent.add_subapp(prefix + "/", app)


def run_app(app: web.Application, host: str, port: int, open_page: bool) -> None:
    """Serve ``app`` until Ctrl+C, saying where."""
    url = f"http://{host}:{port}"

    async def announce(_: web.Application) -> None:
        print(f"Voice is on {url}. Ctrl+C stops it.", flush=True)
        if open_page:
            webbrowser.open(url)

    app.on_startup.append(announce)
    web.run_app(app, host=host, port=port, print=None)


@dataclass
class VoiceAgent:
    """A voice session server: Gemini Live with Cadence's turn-taking around it.

    ``copy`` is who the assistant is and how it speaks (``voice_en.COPY``, Dot's ``voice_tr.COPY``
    or your own ``LiveCopy``). ``work`` gets the tasks the model cannot do by talking (None: talk
    only). ``voices`` are the voices a page may ask for, ``voice`` the default. ``api_key``
    overrides ``GEMINI_API_KEY``. ``allowed_origins`` lists the exact origins of other sites whose
    pages may connect and load the client (``("https://app.example.com",)``). ``authorize`` is
    your own check of each session request (a login cookie, a token), sync or async.
    ``authenticate`` checks the socket's first text frame (a one-time ticket that must not travel
    in the URL), sync or async; only ``True`` accepts. Anything else closes with 1008 before a
    session exists. ``auth_timeout`` is how long that frame may take to arrive.
    ``addressee_judge=True`` (opt-in, off by default) asks a fast text model whom a line opening
    with "Name," is for, and drops the answer to one said to someone else in the room; it needs
    an ``addressee_prompt`` in the copy and a key. When on, those lines and the last 4 lines of
    the conversation go as text to a second Google model. ``None`` (the default) reads
    ``CADENCE_ADDRESSEE_JUDGE`` (only ``on``, 1, yes or true turn it on); an explicit ``True`` or
    ``False`` wins over the environment.
    """

    copy: LiveCopy
    work: Work | None = None
    voices: tuple[str, ...] = DEFAULT_VOICES
    voice: str | None = None
    model: str = DEFAULT_MODEL
    smart_turn: bool = True
    api_key: str | None = None
    allowed_origins: Iterable[str] = ()
    authorize: Authorize | None = None
    authenticate: Authenticate | None = None
    auth_timeout: float = AUTH_TIMEOUT_S
    addressee_judge: bool | None = None
    _judge: turn_end.Judge | None = field(default=None, init=False, repr=False)
    _addressee: addressee.GeminiAddresseeJudge | None = field(default=None, init=False, repr=False)
    _addressee_made: bool = field(default=False, init=False, repr=False)
    _loaded: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.allowed_origins = tuple(self.allowed_origins)

    async def load(self) -> None:
        """Load Smart Turn (the first run downloads 8.7 MB). ``app()`` does it at startup; call
        it yourself before ``conversation()`` on a transport of your own."""
        if self.smart_turn and not self._loaded:
            self._judge = await asyncio.to_thread(load_turn_judge)
        self._loaded = True

    def conversation(
        self,
        send_bytes: Callable[[bytes], Awaitable[None]],
        send_text: Callable[[str], Awaitable[None]],
        voice: str | None = None,
    ) -> GeminiLiveConversation:
        """One session, for a transport of your own (anything that carries the page protocol)."""
        if self.smart_turn and not self._loaded:
            log.warning("VoiceAgent.load() was not awaited: Google ends the turns, not Smart Turn")
        return GeminiLiveConversation(
            send_bytes,
            send_text,
            model=self.model,
            voice=voice if voice in self.voices else self.voice,
            work=as_handler(self.work) if self.work is not None else None,
            turn_judge=self._judge,
            copy=self.copy,
            api_key=self.api_key,
            addressee_judge=self._addressee_judge(),
        )

    def _addressee_judge(self) -> addressee.GeminiAddresseeJudge | None:
        """One judge for every session of this agent, made on the first."""
        if not self._addressee_made:
            self._addressee_made = True
            on = addressee.enabled() if self.addressee_judge is None else self.addressee_judge
            if on:
                self._addressee = addressee.make_judge(self.copy, self.api_key)
            log.info(
                "addressee judge: %s",
                f"on ({addressee.JUDGE_MODEL})" if self._addressee else "off",
            )
        return self._addressee

    async def aclose(self) -> None:
        """Close what the sessions share (the addressee judge's HTTP session)."""
        if self._addressee is not None:
            await self._addressee.aclose()

    def app(self, *, test_controls: bool = False) -> web.Application:
        """The page (``/``), the client (``/static/cadence-voice.js``) and the session (``/ws``).
        ``test_controls`` lets a client trigger a typed turn with a ``say`` message (benchmarks
        and tests only)."""

        def factory(ws: web.WebSocketResponse) -> GeminiLiveConversation:
            return self.conversation(ws.send_bytes, ws.send_str, ws.get("voice"))

        return serve_app(
            factory,
            self.load,
            self.aclose,
            test_controls=test_controls,
            allowed_origins=tuple(self.allowed_origins),
            authorize=self.authorize,
            authenticate=self.authenticate,
            auth_timeout=self.auth_timeout,
        )

    def mount(self, parent: web.Application, prefix: str = "/voice") -> None:
        """Serve the voice under ``prefix`` of an aiohttp app you already run."""
        mount_app(parent, prefix, self.app())

    def run(self, *, host: str = "127.0.0.1", port: int = 8780, open_page: bool = False) -> None:
        """Serve until Ctrl+C."""
        run_app(self.app(), host, port, open_page)

    @classmethod
    def local(
        cls,
        copy: LiveCopy,
        *,
        model: str | None = None,
        voice: str | None = None,
        smart_turn: bool = True,
        allowed_origins: Iterable[str] = (),
        authorize: Authorize | None = None,
        authenticate: Authenticate | None = None,
        auth_timeout: float = AUTH_TIMEOUT_S,
    ) -> LocalVoiceAgent:
        """The free engine, all on this Mac: Apple dictation, Gemma 3 4B on MLX, Pocket TTS.

        ``copy`` must carry ``local`` (``voice_tr.COPY`` and ``voice_en.COPY`` do), and its
        ``language_code`` must be Turkish or English. ``model`` is an MLX chat model repo
        (``None``: Gemma 3 4B, 4-bit); ``voice`` a Pocket voice of that language (``None``:
        ``female_1`` in Turkish, ``alba`` in English). The rest is as for ``VoiceAgent``.
        """
        from .local.agent import LocalVoiceAgent
        from .local.mlx_brain import DEFAULT_REPO

        return LocalVoiceAgent(
            copy,
            model=model or DEFAULT_REPO,
            voice=voice,
            smart_turn=smart_turn,
            allowed_origins=tuple(allowed_origins),
            authorize=authorize,
            authenticate=authenticate,
            auth_timeout=auth_timeout,
        )

    @classmethod
    def gemini(
        cls,
        copy: LiveCopy,
        *,
        work: Work | None = None,
        voices: tuple[str, ...] = DEFAULT_VOICES,
        voice: str | None = None,
        model: str = DEFAULT_MODEL,
        smart_turn: bool = True,
        api_key: str | None = None,
        allowed_origins: Iterable[str] = (),
        authorize: Authorize | None = None,
        authenticate: Authenticate | None = None,
        auth_timeout: float = AUTH_TIMEOUT_S,
        addressee_judge: bool | None = None,
    ) -> VoiceAgent:
        """Gemini Live, the same as ``VoiceAgent(copy, ...)``: named for symmetry with
        ``local``. The microphone audio goes to Google."""
        return cls(
            copy,
            work=work,
            voices=voices,
            voice=voice,
            model=model,
            smart_turn=smart_turn,
            api_key=api_key,
            allowed_origins=allowed_origins,
            authorize=authorize,
            authenticate=authenticate,
            auth_timeout=auth_timeout,
            addressee_judge=addressee_judge,
        )
