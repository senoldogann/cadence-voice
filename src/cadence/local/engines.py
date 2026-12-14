"""What the local voice session needs from the ears, the mouth and the brain.

Three small protocols, so that the session does not know whether the ears are Apple's on-device
recognizer or Whisper, the mouth an Apple voice or an open model, nor the brain a stub, a small
local model or Dot itself.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class Transcript:
    """Words heard so far. ``volatile`` may still change; ``final`` will not."""

    kind: Literal["volatile", "final"]
    text: str
    audio_ms: float  # how much audio the engine had consumed when it produced this


class SpeechToText(Protocol):
    """Continuous streaming recognition of 16 kHz mono s16le audio."""

    async def start(self) -> None: ...

    async def feed(self, pcm: bytes) -> None:
        """More audio, in order, in real time. Between utterances the audio must be digital
        silence (zeros), not room noise: that is what lets the engine close an utterance."""
        ...

    async def end_utterance(self) -> None:
        """The speaker has stopped: close the utterance now and produce its final transcript."""
        ...

    def transcripts(self) -> AsyncIterator[Transcript]: ...

    async def aclose(self) -> None: ...


class TextToSpeech(Protocol):
    """Speech for one piece of text, as 24 kHz mono s16le chunks in playing order."""

    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield audio as soon as it exists. Cancelling the consumer cancels the synthesis.

        A chunk of digital silence is a pause: the session plays it only when sound follows."""
        ...


class Brain(Protocol):
    """Decides what to say. Yields the reply in speakable pieces (sentences), as they are ready."""

    def reply(self, user_text: str) -> AsyncIterator[str]:
        """Cancelling the consumer stops the thinking."""
        ...
