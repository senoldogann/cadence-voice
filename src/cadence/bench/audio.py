"""The bench's sounds: the user's lines spoken by a macOS voice, ESC-50 noises, PCM helpers.

Nothing here is bundled: lines are synthesized with ``say`` and noises are downloaded from
ESC-50 (CC BY-NC) on the first run, checked against the manifest's sha256, and both are kept in
the user cache (``~/.cache/cadence/bench``). All audio is 16 kHz mono signed 16-bit, as the page's
microphone sends it.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tempfile
import urllib.request
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .manifest import Manifest, NoiseClip

MIC_RATE = 16_000
SPEAKER_RATE = 24_000
MIC_FRAME_BYTES = 640  # 20 ms at 16 kHz, what the page sends
SPEAKER_FRAME_BYTES = 960  # 20 ms at 24 kHz
SPEECH_PEAK_RMS = 0.2  # the loudest 20 ms of a line, as a full-scale fraction
NOISE_PEAK_RMS = 0.25  # a noise as loud as a close cough (bench_speech_gate_silero.py "loud")
NOISE_MAX_S = 1.5  # the burst of a noise clip, not its five seconds of padding
ESC50_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/{commit}/audio/{file}"


def cache_dir() -> Path:
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "cadence" / "bench"


def frame_rms(pcm: bytes, frame_bytes: int = MIC_FRAME_BYTES) -> np.ndarray:
    """RMS of each 20 ms frame, as a fraction of full scale."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768
    per = frame_bytes // 2
    count = len(samples) // per
    if count == 0:
        return np.zeros(0, dtype=np.float32)
    frames = samples[: count * per].reshape(count, per)
    rms: np.ndarray = np.sqrt((frames**2).mean(axis=1))  # typed: older numpy stubs say Any
    return rms


def trim(pcm: bytes, *, relative: float = 0.05, max_s: float | None = None) -> bytes:
    """Cut the quiet before the first and after the last frame louder than ``relative`` of the
    loudest one (at most ``max_s`` long). Lines end on their last loud frame, so "the user
    stopped" is the last frame sent."""
    levels = frame_rms(pcm)
    if not len(levels) or float(levels.max()) == 0.0:
        return b""
    loud = np.flatnonzero(levels >= relative * float(levels.max()))
    first, last = int(loud[0]), int(loud[-1]) + 1
    if max_s is not None:
        last = min(last, first + int(max_s * 50))
    return pcm[first * MIC_FRAME_BYTES : last * MIC_FRAME_BYTES]


def normalize(pcm: bytes, peak_rms: float) -> bytes:
    """Scale so the loudest 20 ms frame has ``peak_rms``."""
    levels = frame_rms(pcm)
    top = float(levels.max()) if len(levels) else 0.0
    if top == 0.0:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * (peak_rms / top)
    scaled: bytes = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
    return scaled


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Linear resampling: plenty for a speech gate and a waveform, not for listening tests."""
    if source_rate == target_rate or not len(samples):
        return samples.astype(np.int16)
    count = round(len(samples) * target_rate / source_rate)
    positions = np.linspace(0, len(samples) - 1, count)
    out = np.interp(positions, np.arange(len(samples)), samples.astype(np.float32))
    return out.astype(np.int16)


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Mono int16 samples and the rate of a 16-bit PCM WAV (stereo is averaged)."""
    with wave.open(io.BytesIO(data)) as handle:
        if handle.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is read")
        channels, rate = handle.getnchannels(), handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return samples, rate


def write_wav(path: Path, channels: list[np.ndarray], rate: int) -> None:
    """Write int16 channels of equal length (shorter ones are padded with silence)."""
    length = max(len(c) for c in channels)
    stacked = np.zeros((length, len(channels)), dtype=np.int16)
    for index, channel in enumerate(channels):
        stacked[: len(channel), index] = channel
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(len(channels))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(stacked.tobytes())


Runner = Callable[..., Any]


def synthesize(text: str, voice: str, run: Runner = subprocess.run) -> bytes:
    """``text`` spoken by the macOS voice ``voice``, 16 kHz mono (``say`` embedded commands such
    as ``[[slnc 600]]`` work)."""
    if shutil.which("say") is None or shutil.which("afconvert") is None:
        raise RuntimeError("the bench's lines are spoken by macOS `say`: run it on a Mac")
    with tempfile.TemporaryDirectory() as folder:
        aiff, wav = Path(folder) / "line.aiff", Path(folder) / "line.wav"
        run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{MIC_RATE}", "-c", "1", str(aiff), str(wav)],
            check=True,
        )
        samples, rate = read_wav(wav.read_bytes())
    return resample(samples, rate, MIC_RATE).tobytes()


def speech(
    text: str,
    voice: str,
    *,
    cache: Path | None = None,
    synth: Callable[[str, str], bytes] = synthesize,
) -> bytes:
    """A user line: synthesized once, trimmed, levelled, cached by voice and text."""
    folder = (cache or cache_dir()) / "speech"
    key = hashlib.sha256(f"{voice}\n{text}".encode()).hexdigest()[:24]
    target = folder / f"{key}.pcm"
    if target.is_file():
        cached: bytes = target.read_bytes()
        return cached
    pcm = normalize(trim(synth(text, voice), relative=0.02), SPEECH_PEAK_RMS)
    if not pcm:
        raise RuntimeError(f"the voice {voice!r} produced silence")
    folder.mkdir(parents=True, exist_ok=True)
    target.write_bytes(pcm)
    return pcm


Fetch = Callable[[str], bytes]


def _download(url: str) -> bytes:  # pragma: no cover - the network
    with urllib.request.urlopen(url, timeout=30) as response:
        data: bytes = response.read()
    return data


def noise(
    clip: NoiseClip, commit: str, *, cache: Path | None = None, fetch: Fetch = _download
) -> bytes:
    """An ESC-50 clip's burst at 16 kHz: downloaded once into the cache and checked against its
    sha256 (a cached copy that no longer matches is fetched again; a download that does not
    match is refused)."""
    folder = (cache or cache_dir()) / "esc50"
    original = folder / clip.file
    data = original.read_bytes() if original.is_file() else b""
    if hashlib.sha256(data).hexdigest() != clip.sha256:
        data = fetch(ESC50_URL.format(commit=commit, file=clip.file))
        if hashlib.sha256(data).hexdigest() != clip.sha256:
            raise RuntimeError(f"ESC-50 {clip.file}: checksum mismatch, refused")
        folder.mkdir(parents=True, exist_ok=True)
        original.write_bytes(data)
    samples, rate = read_wav(data)
    pcm = resample(samples, rate, MIC_RATE).tobytes()
    return normalize(trim(pcm, relative=0.1, max_s=NOISE_MAX_S), NOISE_PEAK_RMS)


class SoundBank:
    """Every sound a run needs, rendered or fetched before the first session opens."""

    def __init__(
        self,
        manifest: Manifest,
        *,
        cache: Path | None = None,
        synth: Callable[[str, str], bytes] = synthesize,
        fetch: Fetch = _download,
    ) -> None:
        self._manifest = manifest
        self._cache = cache
        self._synth = synth
        self._fetch = fetch
        self._noises: dict[str, list[bytes]] = {}

    def line(self, language: str, text: str, pause_ms: int = 0) -> bytes:
        voice = self._manifest.language(language).say_voice
        spoken = text.replace("{pause}", str(pause_ms))
        return speech(spoken, voice, cache=self._cache, synth=self._synth)

    def noise(self, kind: str, rep: int) -> bytes:
        if kind not in self._noises:
            self._noises[kind] = [
                noise(clip, self._manifest.esc50_commit, cache=self._cache, fetch=self._fetch)
                for clip in self._manifest.noise_clips(kind)
            ]
        clips = self._noises[kind]
        return clips[rep % len(clips)]
