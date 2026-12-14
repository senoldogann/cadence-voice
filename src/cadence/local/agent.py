"""The free local engine behind ``VoiceAgent.local``: everything runs on this Mac.

    microphone -> Silero -> Apple dictation -> Cadence core -> Gemma 3 4B on MLX -> Pocket TTS

The language comes from the copy: ``LiveCopy.language_code`` picks the dictation locale, the
Pocket voice (Turkish or English), the core's markers and question words, and ``LiveCopy.local``
is what the small model is told. One agent loads the weights once; every connection gets its own
conversation and attention cache.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field

from aiohttp import web

from ..locales.live import LiveCopy, LocalCopy
from .clips import ClipBank, marker_directory
from .conversation import Conversation, local_locale, marker_phrases
from .engines import TextToSpeech
from .mlx_brain import DEFAULT_REPO, MlxBrain, MlxEngine, MlxRuntime
from .server import AUTH_TIMEOUT_S, Authenticate, Authorize, build_app, default_detector
from .session import SendBytes, SendText
from .turn_end import Judge, SmartTurn, fetch_model

log = logging.getLogger("cadence.local")

#: The languages the local engine speaks, and the Pocket voice each starts with.
LOCAL_LANGUAGES: dict[str, str] = {"tr": "female_1", "en": "alba"}


class SharedVoice:
    """Lend synthesis to a connection. Only the owner warms and closes the shared engine."""

    def __init__(self, engine: TextToSpeech) -> None:
        self._engine = engine

    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        return self._engine.synthesize(text)

    async def keep_warm(self) -> None:
        keep = getattr(self._engine, "keep_warm", None)
        if keep is not None:
            await keep()


def local_language(copy: LiveCopy) -> str:
    """The copy's language as the local engine knows it ("tr", "en"), or a ``ValueError``."""
    language = copy.language_code.strip().lower().replace("_", "-").split("-")[0]
    if language not in LOCAL_LANGUAGES:
        raise ValueError(
            f"the local engine speaks {sorted(LOCAL_LANGUAGES)}, not {copy.language_code!r}"
        )
    return language


def local_copy(copy: LiveCopy) -> LocalCopy:
    """What the small model is told, or a ``ValueError``: the engine never falls back to Dot."""
    if copy.local is None:
        raise ValueError(
            "this LiveCopy has no local persona: give it local=LocalCopy(...) "
            "(voice_tr.LOCAL and voice_en.LOCAL are examples)"
        )
    return copy.local


def pocket_voice(language: str, voice: str | None) -> TextToSpeech:  # pragma: no cover - torch
    """The Pocket TTS model of ``language`` with ``voice`` (its first voice when ``None``)."""
    from .pocket import PocketEnglishTTS, PocketTurkishTTS

    chosen = voice or LOCAL_LANGUAGES[language]
    return PocketTurkishTTS(chosen) if language == "tr" else PocketEnglishTTS(chosen)


async def close_voice(tts: TextToSpeech) -> None:
    close = getattr(tts, "aclose", None)
    if close is not None:
        await close()


@dataclass
class LocalVoiceAgent:
    """A voice session server that needs no key and sends nothing anywhere.

    Made with ``VoiceAgent.local(copy)``. Apple silicon and macOS 26 (on-device dictation) only.
    The first start downloads gemma3 4B (3.4 GB) and the Pocket voice into the Hugging Face
    cache.
    """

    copy: LiveCopy
    model: str = DEFAULT_REPO  # an MLX chat model; Gemma 3 is what the persona was tuned on
    voice: str | None = None  # a Pocket voice of the copy's language; ``None``: its first
    smart_turn: bool = True  # Smart Turn hears whether a pause ends the turn
    allowed_origins: Iterable[str] = ()
    authorize: Authorize | None = None
    authenticate: Authenticate | None = None
    auth_timeout: float = AUTH_TIMEOUT_S
    _runtime: MlxRuntime | None = field(default=None, init=False, repr=False)
    _tts: TextToSpeech | None = field(default=None, init=False, repr=False)
    _clips: ClipBank = field(default_factory=ClipBank, init=False, repr=False)
    _judge: Judge | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.allowed_origins = tuple(self.allowed_origins)
        self._language = local_language(self.copy)
        self._local = local_copy(self.copy)
        self._locale = local_locale(self.copy.language_code, self._local)

    @property
    def loaded(self) -> bool:
        return self._runtime is not None

    async def _prepare_voice(self, tts: TextToSpeech) -> ClipBank:
        warm = getattr(tts, "warm_up", None)
        if warm is not None:
            await warm()
        voice = self.voice or LOCAL_LANGUAGES[self._language]
        clips = ClipBank()
        phrases = marker_phrases(self._locale)
        # A custom voice file or URL can change without its name changing.
        if voice.isidentifier():
            directory = await asyncio.to_thread(marker_directory, self._language, voice)
            await clips.prepare_cached(tts, phrases, directory)
        else:
            await clips.prepare(tts, phrases)
        return clips

    async def _prepare_judge(self) -> Judge | None:
        if not self.smart_turn:
            return None
        return await asyncio.to_thread(lambda: SmartTurn(fetch_model()))

    async def _prepare_engines(
        self, runtime: MlxRuntime, tts: TextToSpeech
    ) -> tuple[ClipBank, Judge | None]:
        try:
            async with asyncio.TaskGroup() as group:
                voice = group.create_task(self._prepare_voice(tts))
                group.create_task(runtime.start())
                turn = group.create_task(self._prepare_judge())
        except ExceptionGroup as errors:
            # Preserve the original exception type for callers of load().
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from errors
            raise
        return voice.result(), turn.result()

    async def load(self) -> None:
        """Load the voice, the model and Smart Turn. ``app()`` does it at startup; call it
        yourself before ``conversation()`` on a transport of your own."""
        async with self._lock:  # one load at a time, and never beside aclose()
            if self.loaded:
                return
            tts = pocket_voice(self._language, self.voice)
            runtime: MlxRuntime | None = None
            try:
                runtime = MlxRuntime(MlxEngine(self.model), self._local)
                clips, judge = await self._prepare_engines(runtime, tts)
            except BaseException:  # failed or cancelled: release what was made, then re-raise
                if runtime is not None:
                    runtime.close()
                await close_voice(tts)
                raise
            self._tts, self._runtime, self._judge = tts, runtime, judge
            self._clips = clips

    def conversation(self, send_bytes: SendBytes, send_text: SendText) -> Conversation:
        """One session, for a transport of your own (anything that carries the page protocol)."""
        if self._runtime is None or self._tts is None:
            raise RuntimeError("call `await agent.load()` before `agent.conversation(...)`")
        from .apple import AppleSpeechToText

        conversation = Conversation(
            send_bytes,
            send_text,
            stt=AppleSpeechToText(self.copy.language_code),
            tts=SharedVoice(self._tts),
            brain=MlxBrain(self._runtime, copy=self._local),
            detector=default_detector(),
            locale=self._locale,
            listening=self.copy.listening,
            clips=self._clips,
        )
        if self._judge is not None:
            conversation.use_turn_judge(self._judge)
        return conversation

    async def aclose(self) -> None:
        """Release the model's worker and the voice. A load in progress finishes first."""
        async with self._lock:
            runtime, self._runtime = self._runtime, None
            tts, self._tts = self._tts, None
            self._judge = None
            if runtime is not None:
                runtime.close()
            if tts is not None:
                await close_voice(tts)

    def app(self, *, test_controls: bool = False) -> web.Application:
        """The page (``/``), the client (``/static/cadence-voice.js``) and the session (``/ws``)."""

        async def load(_: web.Application) -> None:
            await self.load()

        app = self._routes(test_controls)
        app.on_startup.append(load)
        return app

    def _routes(self, test_controls: bool) -> web.Application:
        async def close(_: web.Application) -> None:
            await self.aclose()

        def factory(ws: web.WebSocketResponse) -> Conversation:
            return self.conversation(ws.send_bytes, ws.send_str)

        app = build_app(
            factory,
            test_controls=test_controls,
            allowed_origins=tuple(self.allowed_origins),
            authorize=self.authorize,
            authenticate=self.authenticate,
            auth_timeout=self.auth_timeout,
        )

        app.on_cleanup.append(close)
        return app

    def mount(self, parent: web.Application, prefix: str = "/voice") -> None:
        """Serve the voice under ``prefix`` of an aiohttp app you already run."""
        from ..voice import mount_app

        mount_app(parent, prefix, self.app())

    def run(self, *, host: str = "127.0.0.1", port: int = 8780, open_page: bool = False) -> None:
        """Serve until Ctrl+C."""
        from .startup import run_local_server

        run_local_server(self, host, port, open_page, False)
