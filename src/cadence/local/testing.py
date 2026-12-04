"""Stand-in engines for tests and benchmarks of the transport and the interruption path."""

from __future__ import annotations

import math
import struct
from collections.abc import AsyncIterator

from . import protocol


class ToneSynth:
    """ "Speech" that is a quiet 220 Hz tone, ``seconds`` long, produced faster than real time like
    a real synthesizer, in 100 ms chunks. Good for measuring how fast an interruption stops it."""

    def __init__(self, seconds: float = 4.0) -> None:
        self._seconds = seconds

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        per_chunk = protocol.SPEAKER_RATE // 10
        for chunk in range(int(self._seconds * 10)):
            offset = chunk * per_chunk
            yield b"".join(
                struct.pack(
                    "<h",
                    int(3000 * math.sin(2 * math.pi * 220 * (offset + i) / protocol.SPEAKER_RATE)),
                )
                for i in range(per_chunk)
            )
