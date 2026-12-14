"""The speech gate between the page's microphone and Gemini Live.

Google's speech detector reacts to any sound, and once it hears the user cut in the answer is
gone for good: a cough, a click or a knock stopped Dot mid-sentence. So Google hears silence
until Silero VAD (shipped in the package, ``silero.py``, run on the CPU here) is sure a person
is talking:

- while Dot speaks, 5 of the last 6 windows (32 ms each) at speech probability >= 0.9;
- while Dot is silent, 4 of the last 5 at >= 0.85 (a little faster; a false start costs less).

Then the gate opens, the last ~320 ms go first (the first syllable is not lost) and the rest
follows live; after 400 ms without speech it closes again. Measured on real clips
(local/bench_speech_gate_silero.py, ESC-50 coughs, sneezes, clicks, keys, knocks, ticks and
FLEURS Turkish speech, 2026-12-03): 1 wrong opening in 72 noise plays (a loud voiced cough),
every speech clip opened, about 160 ms after the voice began. A pitch-only check in the page
opened on 7 of 10 loud coughs and was dropped.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

WINDOW = 512  # samples at 16 kHz: the window Silero scores
WINDOW_BYTES = WINDOW * 2
ONSET_WINDOWS = 10  # ~320 ms sent along when the gate opens
CLOSE_WINDOWS = 13  # ~400 ms without speech closes it
CLOSE_BELOW = 0.5


@dataclass(frozen=True, slots=True)
class Rule:
    needed: int
    window: int
    threshold: float


WHILE_SPEAKING = Rule(5, 6, 0.9)
WHILE_SILENT = Rule(4, 5, 0.85)

Scorer = Callable[[np.ndarray], float]


@dataclass(slots=True)
class GateResult:
    audio: list[bytes]  # what Google hears: silence while closed
    opened: bool = False  # the gate opened on this call
    closed: bool = False  # the gate closed on this call
    quiet_ms: int = 0  # how long the microphone has been without speech, at the end of the call


class SpeechGate:
    def __init__(self, scorer: Scorer | None = None) -> None:
        self._score = scorer or _silero()
        self._pending = b""
        self._onset: deque[bytes] = deque(maxlen=ONSET_WINDOWS)
        self._recent: deque[float] = deque(  # speech probabilities
            maxlen=max(WHILE_SPEAKING.window, WHILE_SILENT.window)
        )
        self._quiet = 0
        self._strong_windows = 0
        self._silent_windows = 0  # windows in a row without speech, open or closed
        self.open = False

    def feed(self, pcm: bytes, *, dot_speaking: bool) -> GateResult:
        self._pending += pcm
        result = GateResult(audio=[])
        rule = WHILE_SPEAKING if dot_speaking else WHILE_SILENT
        while len(self._pending) >= WINDOW_BYTES:
            chunk, self._pending = self._pending[:WINDOW_BYTES], self._pending[WINDOW_BYTES:]
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768
            probability = float(self._score(samples[None, :]))
            self._recent.append(probability)
            self._strong_windows = (
                self._strong_windows + 1 if probability >= WHILE_SPEAKING.threshold else 0
            )
            self._silent_windows = 0 if probability >= CLOSE_BELOW else self._silent_windows + 1
            if self.open:
                self._quiet = 0 if probability >= CLOSE_BELOW else self._quiet + 1
                result.audio.append(chunk)
                if self._quiet >= CLOSE_WINDOWS:
                    self.open, result.closed = False, True
                    self._recent.clear()
                continue
            self._onset.append(chunk)
            if _meets(rule, self._recent):
                self.open, result.opened, self._quiet = True, True, 0
                result.audio.extend(self._onset)
                self._onset.clear()
            else:
                result.audio.append(bytes(WINDOW_BYTES))
        result.quiet_ms = self._silent_windows * WINDOW * 1000 // 16000
        return result

    @property
    def strong_speech_ms(self) -> int:
        """Consecutive high-confidence voice in microphone time."""
        return self._strong_windows * WINDOW * 1000 // 16000

    def voiced(self, *, dot_speaking: bool) -> bool:
        """The recent windows meet the gate's own opening rule: a voice, not a blip."""
        return _meets(WHILE_SPEAKING if dot_speaking else WHILE_SILENT, self._recent)


def _meets(rule: Rule, recent: deque[float]) -> bool:
    return sum(p >= rule.threshold for p in list(recent)[-rule.window :]) >= rule.needed


def _silero() -> Scorer:  # pragma: no cover - loads the model
    from .silero import SileroVad

    return SileroVad()
