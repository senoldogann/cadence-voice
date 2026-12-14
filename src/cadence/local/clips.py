"""Short sounds ("hı hı", "hmm") rendered once and played from memory.

Waiting for a synthesis would take as long as the sound is worth, so every phrase of the
pre-rendered marker functions is turned into audio at start-up. A phrase that fails to render is
skipped: that backchannel simply never plays.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np

from .engines import TextToSpeech
from .protocol import SPEAKER_RATE

log = logging.getLogger("cadence.local")

_MAX_CLIP_S = 2.0  # a "hmm" longer than this is a synthesis fault, not a sound


def trim_marker(pcm: bytes) -> bytes:
    """Remove synthesized padding around a marker, keeping breaths and internal pauses."""
    frame = SPEAKER_RATE // 100  # 10 ms
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if samples.size < frame:
        return pcm
    frames = np.pad(samples, (0, -len(samples) % frame)).reshape(-1, frame)
    rms = np.sqrt((frames**2).mean(axis=1))
    voiced = np.flatnonzero(rms > 0.03 * rms.max())
    if not voiced.size:
        return pcm
    start = max(0, int(voiced[0]) - 3)
    end = int(voiced[-1]) + 1 + 6
    return pcm[start * frame * 2 : end * frame * 2]


def scale_pcm(pcm: bytes, volume: float) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) * volume
    return bytes(np.clip(samples, -32768, 32767).astype("<i2").tobytes())


class ClipBank:
    def __init__(self) -> None:
        self._clips: dict[str, bytes] = {}

    def __contains__(self, phrase: str) -> bool:
        return phrase in self._clips

    def __len__(self) -> int:
        return len(self._clips)

    def get(self, phrase: str) -> bytes | None:
        return self._clips.get(phrase)

    def add(self, phrase: str, pcm: bytes) -> None:
        self._clips[phrase] = pcm

    async def prepare(self, tts: TextToSpeech, phrases: Iterable[str]) -> int:
        """Render every phrase not yet held; returns how many clips the bank has now."""
        for phrase in dict.fromkeys(phrases):
            if phrase in self._clips:
                continue
            try:
                pcm = b"".join([chunk async for chunk in tts.synthesize(phrase)])
            except Exception:
                log.exception("could not render the clip %r", phrase)
                continue
            if 0 < len(pcm) <= _MAX_CLIP_S * SPEAKER_RATE * 2:
                self._clips[phrase] = trim_marker(pcm)
            else:
                log.warning("dropped the clip %r: %d bytes", phrase, len(pcm))
        return len(self._clips)
