"""Pocket TTS for Turkish and English: open weights, no key, streams while it generates.

The Turkish package (``pip install pocket-tts-turkish``, Apache-2.0 code, CC-BY-4.0 weights: credit
"Pocket TTS Turkish, wite-tech, after Kyutai Pocket TTS" wherever the voice is shown) is imported
only when a voice is first needed, so the rest of Cadence works without it. Measured on an Apple M4
(``docs/research/local-voice/tts-natural-A.md``): first audio 70 to 220 ms, about 1.2 GB of memory.

One worker runs the model serially. Each piece has a separate output queue, so a listener who
pauses playback does not block the next connection after the worker finishes that piece.

The Turkish model pads every piece: about 180 ms of quiet before the first sound, and after its end
mark the library goes on for 240 to 400 ms, in which the model made a noise in 8 of 30 pieces
(dictation heard a word in one of them). So each piece is cut at the end mark, the quiet before
its first sound is dropped, and what follows its last sound is a pause chosen by the mark the text
ends on (``shape_edges``). That pause is digital silence in a chunk of its own: the session plays
it only when more speech follows.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncGenerator, Callable, Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..locales import voice_en, voice_tr
from . import protocol

if TYPE_CHECKING:
    from torch import Tensor

    _VoiceState = dict[str, dict[str, Tensor]]

log = logging.getLogger("cadence.local")

Samples = NDArray[np.float32]

_END = object()

_WINDOW_S = 0.01  # the edges of a piece are found in 10 ms windows
_QUIET_RMS = 0.004  # the model's own silence measures 0.0001, its softest consonants 0.01
_LEAD_S = 0.02  # kept before the first sound, so that a soft onset is not clipped
_DECAY_S = 0.06  # kept after the last sound: the end of a vowel, not the model's idle frames
_SENTENCE_PAUSE_S = 0.28
_CLAUSE_PAUSE_S = 0.14
_SENTENCE_END = frozenset(".!?…")
_CLAUSE_END = frozenset(",;:")
_CLOSERS = "\"'”’)»"


class _Speaker(Protocol):
    @property
    def sample_rate(self) -> int: ...


_SpeakerT = TypeVar("_SpeakerT", bound=_Speaker)


class _Model(_Speaker, Protocol):
    def stream(self, text: str, **options: Any) -> Iterator[Any]: ...


class _EnglishModel(_Speaker, Protocol):
    def get_state_for_audio_prompt(self, voice: str, /) -> _VoiceState: ...

    def generate_audio_stream(
        self,
        model_state: _VoiceState,
        text_to_generate: str,
        /,
        *,
        frames_after_eos: int,
        copy_state: bool,
        stop: threading.Event,
    ) -> Iterator[Tensor | Samples]: ...


def _load_english(threads: int | None) -> _EnglishModel:  # pragma: no cover - needs the model
    try:
        from pocket_tts import TTSModel
    except ImportError as error:
        raise RuntimeError("Pocket TTS is not installed: pip install pocket-tts") from error
    if threads is not None:  # torch takes every core otherwise, and the Mac must stay usable
        import torch

        torch.set_num_threads(threads)
    # pocket-tts logs every piece at INFO (timers, speed); the session log keeps the turns readable
    logging.getLogger("pocket_tts").setLevel(logging.WARNING)
    model: _EnglishModel = TTSModel.load_model(language="english")
    return model


def _load_pocket(device: str, threads: int | None) -> _Model:
    try:
        from pocket_tts_turkish import TurkishTTS
    except ImportError as error:  # pragma: no cover - depends on the optional package
        raise RuntimeError(
            "Pocket TTS Turkish is not installed: pip install pocket-tts-turkish"
        ) from error
    if threads is not None:  # pragma: no cover - needs torch
        import torch

        torch.set_num_threads(threads)
    speaker: _Model = TurkishTTS.from_pretrained(device=device)  # pragma: no cover
    _end_at_the_end_mark(speaker)  # pragma: no cover
    return speaker  # pragma: no cover


def _end_at_the_end_mark(speaker: _Model) -> None:  # pragma: no cover - needs the real model
    """Turn off the frames pocket-tts adds after a piece's end mark (three to five by its own
    choice): that is where the noises are. The end mark itself comes 80 to 320 ms after the last
    sound, so nothing spoken is cut."""
    engine = getattr(speaker, "_model", None)
    if engine is None or not hasattr(engine, "model_recommended_frames_after_eos"):
        raise RuntimeError(
            "this pocket-tts has no model_recommended_frames_after_eos: the frames it adds "
            "after a piece's end mark can no longer be turned off here"
        )
    engine.model_recommended_frames_after_eos = 0


def pause_after(text: str) -> float:
    """Seconds of silence that belong after a spoken piece, from the mark it ends on."""
    last = text.rstrip().rstrip(_CLOSERS)[-1:]
    if last in _SENTENCE_END:
        return _SENTENCE_PAUSE_S
    if last in _CLAUSE_END:
        return _CLAUSE_PAUSE_S
    return 0.0  # cut in the middle of a clause: the next piece goes on with the phrase


def shape_edges(chunks: Iterable[Samples | Tensor], rate: int, pause_s: float) -> Iterator[Samples]:
    """Drop the quiet before a piece's first sound and replace the quiet after its last sound
    with ``pause_s`` of digital silence, in a chunk of its own.

    Quiet inside the piece is kept as the model made it: it is held back only until the next
    sound shows that it was a pause between words. A piece with no sound at all yields nothing."""
    window = max(1, round(rate * _WINDOW_S))
    lead: deque[Samples] = deque(maxlen=max(1, round(_LEAD_S / _WINDOW_S)))
    held: list[Samples] = []  # quiet windows after the last sound so far
    rest: Samples = np.zeros(0, dtype=np.float32)
    started = False
    for chunk in chunks:
        samples = np.concatenate([rest, np.asarray(chunk, dtype=np.float32).reshape(-1)])
        whole = len(samples) - len(samples) % window
        rest = samples[whole:]
        out: list[Samples] = []
        for start in range(0, whole, window):
            piece = samples[start : start + window]
            if float(np.sqrt(np.mean(piece * piece))) < _QUIET_RMS:
                (held if started else lead).append(piece)
                continue
            out += [*lead, *held, piece]
            lead.clear()
            held.clear()
            started = True
        if out:
            yield np.concatenate(out)
    if not started:
        return
    decay = np.concatenate([*held, rest])[: round(rate * _DECAY_S)]
    if len(decay):
        yield decay
    if pause_s > 0:
        yield np.zeros(round(rate * pause_s), dtype=np.float32)


def to_pcm16(samples: Any) -> bytes:
    """float32 samples in [-1, 1] to s16le bytes; out-of-range values are clipped, not wrapped."""
    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    return bytes((np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


class _PocketTTS(ABC, Generic[_SpeakerT]):
    """Load and stream on a single worker, with one cancellation event per piece."""

    def __init__(self, loader: Callable[[], _SpeakerT], warmup: str) -> None:
        self._warmup = warmup
        self._loader = loader
        self._model: _SpeakerT | None = None
        # One thread: the model is not re-entrant, and a single busy core keeps the Mac usable.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket-tts")

    @abstractmethod
    def _stream(
        self, model: _SpeakerT, text: str, stop: threading.Event
    ) -> Generator[Samples | Tensor, None, None]: ...

    async def warm_up(self) -> None:
        """Load the model and render a short word before the first real answer."""
        async with contextlib.aclosing(self.synthesize(self._warmup)) as pieces:
            async for _ in pieces:
                pass

    async def keep_warm(self) -> None:
        """Render the short word again. A voice that has not run for a while is put away by
        macOS when other programs want the memory, and the next answer waits until it is back."""
        await self.warm_up()

    async def synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        stop = threading.Event()

        def pump() -> None:
            try:
                if stop.is_set():
                    return  # cancelled while queued behind another connection
                if self._model is None:
                    self._model = self._loader()
                if stop.is_set():
                    return  # cancelled during loading, before preparing the voice
                if self._model.sample_rate != protocol.SPEAKER_RATE:
                    raise RuntimeError(
                        f"voice runs at {self._model.sample_rate} Hz, "
                        f"the page plays {protocol.SPEAKER_RATE} Hz"
                    )
                raw = self._stream(self._model, text, stop)
                try:
                    for piece in shape_edges(raw, protocol.SPEAKER_RATE, pause_after(text)):
                        if stop.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, to_pcm16(piece))
                finally:
                    raw.close()  # here, on this worker, before the next piece may start
            except Exception as error:
                loop.call_soon_threadsafe(queue.put_nowait, error)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _END)

        job = loop.run_in_executor(self._pool, pump)
        try:
            while (item := await queue.get()) is not _END:
                if isinstance(item, Exception):
                    raise item
                assert isinstance(item, bytes)
                if item:
                    yield item
        finally:
            stop.set()  # the consumer left (interruption) or the text ended: stop generating
            with contextlib.suppress(Exception):
                await asyncio.shield(job)

    async def aclose(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class PocketTurkishTTS(_PocketTTS[_Model]):
    """``TextToSpeech`` for the local session. ``voice`` is one of female_1..3 / male_1..3."""

    def __init__(
        self,
        voice: str = "female_1",
        *,
        emotion: str | None = None,
        seed: int | None = None,
        device: str = "cpu",
        threads: int | None = 2,
        loader: Callable[[], _Model] | None = None,
    ) -> None:
        super().__init__(loader or (lambda: _load_pocket(device, threads)), voice_tr.TTS_WARMUP)
        self._options: dict[str, Any] = {"voice": voice}
        if emotion is not None:
            self._options["emotion"] = emotion
        if seed is not None:
            self._options["seed"] = seed

    def _stream(
        self, model: _Model, text: str, stop: threading.Event
    ) -> Generator[Samples, None, None]:
        yield from model.stream(text, **self._options)


class PocketEnglishTTS(_PocketTTS[_EnglishModel]):
    """Speak with one predefined English voice, reusing its prompt state across pieces."""

    def __init__(
        self,
        voice: str = "alba",
        *,
        threads: int | None = 2,
        loader: Callable[[], _EnglishModel] | None = None,
    ) -> None:
        super().__init__(loader or (lambda: _load_english(threads)), voice_en.TTS_WARMUP)
        self._voice = voice
        self._state: _VoiceState | None = None

    def _stream(
        self, model: _EnglishModel, text: str, stop: threading.Event
    ) -> Generator[Samples | Tensor, None, None]:
        if self._state is None:
            self._state = model.get_state_for_audio_prompt(self._voice)
        stream = model.generate_audio_stream(
            self._state, text, frames_after_eos=0, copy_state=True, stop=stop
        )
        try:
            for chunk in stream:  # noqa: UP028 - ``yield from`` would close ``stream`` on close
                yield chunk
        finally:
            # pocket-tts joins its decoder thread only at the end of the stream. A stopped piece
            # is read to that end (``stop`` makes it a few frames) and dropped, so the next piece
            # never decodes beside the last one's thread.
            for _ in stream:
                pass
