"""Cartesia Sonic as an optional mouth, through the LiveKit Inference gateway.

Never the default: the text of every reply leaves this Mac for a cloud service, and a LiveKit
project (``LIVEKIT_URL``, ``LIVEKIT_API_KEY``, ``LIVEKIT_API_SECRET`` in ``.env``) is needed.
It is here because it is the voice the author preferred by ear (2026-12-03): first audio about
125 to 165 ms. ``--tts cartesia`` switches it on; ``--tts pocket`` is still the open, offline one.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

import aiohttp
import numpy as np

from . import protocol

log = logging.getLogger("cadence.local")

DEFAULT_MODEL = "cartesia/sonic-3.6"
# Cartesia's Turkish voices; the author picked both by a blind listen (2026-12-03,
# local/tts/bench_human_lines.py): Leyla as the female voice, Taylan as the male one.
VOICES = {
    "leyla": "fa7bfcdc-603c-4bf1-a600-a371400d2f8c",
    "taylan": "c1cfee3d-532d-47f8-8dd2-8e5b2b66bf1d",
}


def voice_id(name: str) -> str:
    """A voice name (``leyla``, ``taylan``, or Pocket's ``male_*`` / ``female_*``) to its id."""
    if name in VOICES:
        return VOICES[name]
    if name.startswith(("male_", "female_")):  # the default --voice is Pocket's
        return VOICES["taylan" if name.startswith("male") else "leyla"]
    raise ValueError(f"unknown Cartesia voice {name!r}; known: {', '.join(VOICES)}")


def to_speaker_rate(pcm: bytes, rate: int) -> bytes:
    """s16le mono at ``rate`` to the 24 kHz the page plays (linear; a no-op at 24 kHz)."""
    if rate == protocol.SPEAKER_RATE or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    count = round(len(samples) * protocol.SPEAKER_RATE / rate)
    positions = np.linspace(0, len(samples) - 1, count)
    return bytes(np.interp(positions, np.arange(len(samples)), samples).astype("<i2").tobytes())


class CartesiaTTS:  # pragma: no cover - talks to the cloud; measured, see docs/LOCAL_VOICE.md
    """``TextToSpeech`` over ``livekit.agents.inference.TTS`` (streams while it generates)."""

    def __init__(self, model: str = DEFAULT_MODEL, voice: str | None = None) -> None:
        self._model = model
        self._voice = voice
        self._session: aiohttp.ClientSession | None = None
        self._tts: Any = None

    def _engine(self) -> Any:
        if self._tts is None:
            from livekit.agents import inference

            self._session = aiohttp.ClientSession()
            options: dict[str, Any] = {
                "model": self._model,
                "language": "tr",
                "sample_rate": protocol.SPEAKER_RATE,
                "http_session": self._session,
            }
            if self._voice:
                options["voice"] = self._voice
            self._tts = inference.TTS(**options)
        return self._tts

    async def warm_up(self) -> None:
        async for _ in self.synthesize("Merhaba"):
            pass

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        async with self._engine().synthesize(text) as stream:
            async for event in stream:
                yield to_speaker_rate(bytes(event.frame.data), int(event.frame.sample_rate))

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()
