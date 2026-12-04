"""Backchannels as pre-rendered audio on a track of their own.

Why not ``session.say("mm-hmm")``? Because speech queued through the session goes through the
agent's state machine: it flips the agent to *speaking*, competes with the real reply, can be
treated as the agent talking over the user, and lands in the chat history. A backchannel should
be none of those things. So the phrases are synthesized once (and cached per process), and a
clip is mixed in on the background-audio track at the moment the policy asks for it: zero
synthesis latency at play time, no change to conversation state.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from typing import Any, Generic, Protocol, TypeVar

log = logging.getLogger("cadence.backchannel_audio")

Frame = TypeVar("Frame")
Clip = list[Any]


class _PlayHandle(Protocol):
    def stop(self) -> None: ...


class _Mixer(Protocol):
    def play(self, audio: Any) -> _PlayHandle: ...


class ClipLibrary(Generic[Frame]):
    """Renders short phrases once and keeps them. Failures are logged, never raised: a missing
    clip only means that backchannel is skipped."""

    def __init__(
        self,
        synthesize: Callable[[str], Awaitable[list[Frame]]],
        *,
        cache: dict[str, list[Frame]] | None = None,
        key_prefix: str = "",
        concurrency: int = 4,
    ) -> None:
        self._synthesize = synthesize
        self._cache: dict[str, list[Frame]] = cache if cache is not None else {}
        self._prefix = key_prefix
        self._gate = asyncio.Semaphore(concurrency)

    def _key(self, phrase: str) -> str:
        return f"{self._prefix}|{phrase}"

    async def prepare(self, phrases: Iterable[str]) -> int:
        """Render every phrase not yet cached; return how many clips are now available."""
        await asyncio.gather(*(self._render(p) for p in dict.fromkeys(phrases)))
        return len(self._cache)

    async def _render(self, phrase: str) -> None:
        key = self._key(phrase)
        if key in self._cache:
            return
        async with self._gate:
            try:
                frames = await self._synthesize(phrase)
            except Exception:
                log.exception("could not render backchannel %r", phrase)
                return
        if frames:
            self._cache[key] = frames

    def get(self, phrase: str) -> list[Frame] | None:
        return self._cache.get(self._key(phrase))


class BackchannelPlayer(Generic[Frame]):
    """Plays a cached clip on the mixer; at most one clip at a time, stoppable at any moment."""

    def __init__(
        self,
        library: ClipLibrary[Frame],
        mixer: _Mixer,
        *,
        to_audio: Callable[[AsyncIterator[Frame]], Any] = lambda source: source,
    ) -> None:
        """``to_audio`` wraps the frame iterator before it is mixed (e.g. to set the volume)."""
        self._library = library
        self._mixer = mixer
        self._to_audio = to_audio
        self._handle: _PlayHandle | None = None

    def play(self, phrase: str) -> bool:
        """Start the clip for ``phrase``. Returns ``False`` when it is not ready (skip quietly)."""
        frames = self._library.get(phrase)
        if frames is None:
            return False
        self.stop()
        self._handle = self._mixer.play(self._to_audio(_iterate(frames)))
        return True

    def stop(self) -> None:
        if self._handle is not None:
            self._handle.stop()
            self._handle = None


async def _iterate(frames: list[Frame]) -> AsyncIterator[Frame]:
    for frame in frames:
        yield frame


# --------------------------------------------------------------------------- LiveKit glue

MIXER_SAMPLE_RATE = 48_000


async def synthesize_to_frames(tts: Any, text: str) -> list[Any]:
    """Run a LiveKit TTS once and return mono 48 kHz frames, the format of the background mixer."""
    from livekit import rtc  # imported lazily: the module stays importable without LiveKit

    resampler: Any = None
    frames: list[Any] = []
    async with tts.synthesize(text) as stream:
        async for event in stream:
            frame = event.frame
            if frame.sample_rate != MIXER_SAMPLE_RATE or frame.num_channels != 1:
                if resampler is None:
                    resampler = rtc.AudioResampler(
                        frame.sample_rate, MIXER_SAMPLE_RATE, num_channels=frame.num_channels
                    )
                frames.extend(resampler.push(frame))
            else:
                frames.append(frame)
    if resampler is not None:
        frames.extend(resampler.flush())
    return frames
