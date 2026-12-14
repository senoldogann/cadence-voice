"""Pocket TTS Turkish as the local mouth: open weights, no key, streams while it generates.

The package (``pip install pocket-tts-turkish``, Apache-2.0 code, CC-BY-4.0 weights: credit
"Pocket TTS Turkish, wite-tech, after Kyutai Pocket TTS" wherever the voice is shown) is imported
only when a voice is first needed, so the rest of Cadence works without it. Measured on an Apple M4
(``docs/research/local-voice/tts-natural-A.md``): first audio 70 to 220 ms, about 1.2 GB of memory.

One worker runs the model serially. Each piece has a separate output queue, so a listener who
pauses playback does not block the next connection after the worker finishes that piece.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np

from . import protocol

log = logging.getLogger("cadence.local")

_WARM_UP_TEXT = "Merhaba."
_END = object()


class _Model(Protocol):
    sample_rate: int

    def stream(self, text: str, **options: Any) -> Iterator[Any]: ...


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
    model: _Model = TurkishTTS.from_pretrained(device=device)  # pragma: no cover
    return model  # pragma: no cover


def to_pcm16(samples: Any) -> bytes:
    """float32 samples in [-1, 1] to s16le bytes; out-of-range values are clipped, not wrapped."""
    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    return bytes((np.clip(array, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


class PocketTurkishTTS:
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
        self._options: dict[str, Any] = {"voice": voice}
        if emotion is not None:
            self._options["emotion"] = emotion
        if seed is not None:
            self._options["seed"] = seed
        self._loader = loader or (lambda: _load_pocket(device, threads))
        self._model: _Model | None = None
        # One thread: the model is not re-entrant, and a single busy core keeps the Mac usable.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pocket-tts")

    async def warm_up(self) -> None:
        """Load the model and render one short word, so the first real answer is not 400 ms late."""
        async with contextlib.aclosing(self._run(_WARM_UP_TEXT)) as pieces:
            async for _ in pieces:
                pass

    async def keep_warm(self) -> None:
        """Render the short word again. A voice that has not run for a while is put away by
        macOS when other programs want the memory, and the next answer waits until it is back."""
        await self.warm_up()

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        async with contextlib.aclosing(self._run(text)) as pieces:
            async for chunk in pieces:
                yield chunk

    async def _run(self, text: str) -> AsyncGenerator[bytes, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        stop = threading.Event()

        def pump() -> None:
            try:
                if stop.is_set():
                    return  # cancelled while queued behind another connection
                if self._model is None:
                    self._model = self._loader()
                if self._model.sample_rate != protocol.SPEAKER_RATE:
                    raise RuntimeError(
                        f"voice runs at {self._model.sample_rate} Hz, "
                        f"the page plays {protocol.SPEAKER_RATE} Hz"
                    )
                for piece in self._model.stream(text, **self._options):
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, to_pcm16(piece))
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
