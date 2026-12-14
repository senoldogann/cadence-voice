"""Short sounds ("hı hı", "hmm") rendered once and played from memory.

Waiting for a synthesis would take as long as the sound is worth, so every phrase of the
pre-rendered marker functions is loaded from disk or synthesized at startup. A failed
render skips that backchannel.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .engines import TextToSpeech
from .protocol import SPEAKER_RATE

log = logging.getLogger("cadence.local")

_MAX_CLIP_S = 2.0  # a "hmm" longer than this is a synthesis fault, not a sound
_MAX_BYTES = int(_MAX_CLIP_S * SPEAKER_RATE * 2)


def marker_directory(language: str, voice: str) -> Path:
    """Only stock Pocket markers live here. Bump the format when shaping changes."""
    versions = [version("pocket-tts")]
    if language == "tr":
        versions.append(version("pocket-tts-turkish"))
    key = "\0".join(["v1", str(SPEAKER_RATE), language, voice, *versions])
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "cadence" / "markers" / hashlib.sha256(key.encode()).hexdigest()


def _marker_file(directory: Path, phrase: str) -> Path:
    return directory / hashlib.sha256(phrase.encode()).hexdigest()


def _read_markers(directory: Path, phrases: list[str]) -> dict[str, bytes]:
    clips: dict[str, bytes] = {}
    for phrase in phrases:
        path = _marker_file(directory, phrase)
        try:
            with path.open("rb") as source:
                checksum = source.read(32)
                pcm = source.read(_MAX_BYTES + 1)
        except FileNotFoundError:
            continue
        if (
            0 < len(pcm) <= _MAX_BYTES
            and len(pcm) % 2 == 0
            and checksum == hashlib.sha256(pcm).digest()
        ):
            clips[phrase] = pcm
        else:
            log.warning("Regenerating invalid marker", extra={"path": str(path)})
    return clips


def _write_markers(directory: Path, clips: dict[str, bytes]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        temp = Path(staging) / "clip"
        for phrase, pcm in clips.items():
            temp.write_bytes(hashlib.sha256(pcm).digest() + pcm)
            temp.replace(_marker_file(directory, phrase))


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

    async def prepare_cached(
        self, tts: TextToSpeech, phrases: Iterable[str], directory: Path
    ) -> None:
        """Load valid markers and publish new ones atomically, even across processes."""
        unique = list(dict.fromkeys(phrases))
        cached = await asyncio.to_thread(_read_markers, directory, unique)
        self._clips.update(cached)
        missing = [phrase for phrase in unique if phrase not in cached]
        if missing:
            await self.prepare(tts, missing)
            rendered = {key: self._clips[key] for key in missing if key in self._clips}
            await asyncio.to_thread(_write_markers, directory, rendered)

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
            if 0 < len(pcm) <= _MAX_BYTES:
                self._clips[phrase] = trim_marker(pcm)
            else:
                log.warning("dropped the clip %r: %d bytes", phrase, len(pcm))
        return len(self._clips)
