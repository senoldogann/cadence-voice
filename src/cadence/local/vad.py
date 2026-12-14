"""Streaming speech/silence detection on 16 kHz mono s16le audio, local and with no cloud.

The model is Silero VAD (an ONNX file that ships in this package, ``silero.py``; nothing is
downloaded and no LiveKit is involved). It scores 32 ms windows. This module turns the
scores into four events, in the *audio's own time* (not the wall clock), so a replayed recording
and a live microphone give the same events:

``start``  speech began (``min_speech_s`` of speech in a row)
``pause``  the speaker went quiet for ``pause_s``: early enough for a short "hı hı"
``end``    the speaker has been quiet for ``end_s``: the turn may be over
``resume`` speech came back after a ``pause``, before the ``end``

The hysteresis (``activation`` above ``deactivation``) keeps one breath or one click from
flipping the state at every window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 512  # 32 ms: the window the model scores
WINDOW_S = WINDOW_SAMPLES / SAMPLE_RATE

EventKind = Literal["start", "pause", "resume", "end"]


@dataclass(frozen=True, slots=True)
class VadEvent:
    kind: EventKind
    at_s: float  # audio time of the event: when the window that decided it ended
    probability: float


class SpeechDetector:
    def __init__(
        self,
        scorer: Callable[[np.ndarray], float] | None = None,
        *,
        activation: float = 0.5,
        deactivation: float = 0.35,
        min_speech_s: float = 0.064,
        pause_s: float = 0.16,
        end_s: float = 0.32,
    ) -> None:
        if not 0 < deactivation <= activation < 1:
            raise ValueError("need 0 < deactivation <= activation < 1")
        if not 0 < pause_s <= end_s:
            raise ValueError("need 0 < pause_s <= end_s")
        self._score = scorer or _silero_scorer()
        self._activation = activation
        self._deactivation = deactivation
        self._min_speech_windows = max(1, round(min_speech_s / WINDOW_S))
        self._pause_windows = max(1, round(pause_s / WINDOW_S))
        self._normal_end_windows = max(self._pause_windows, round(end_s / WINDOW_S))
        self._pending: np.ndarray = np.zeros(0, dtype=np.float32)
        self._windows_seen = 0
        self._end_windows = self._normal_end_windows
        self._speaking = False
        self._paused = False
        self._speech_run = 0
        self._speech_peak = 0.0
        self._silence_run = 0
        self.reset()

    @property
    def audio_time_s(self) -> float:
        """How much audio has been heard so far (the clock of the events' ``at_s``)."""
        return self._windows_seen * WINDOW_S

    @property
    def continuous_speech_s(self) -> float:
        """Voiced audio in the current run, excluding the release silence."""
        return self._speech_run * WINDOW_S

    @property
    def speech_peak(self) -> float:
        """Highest speech probability since the last unvoiced window."""
        return self._speech_peak

    @property
    def pause_silence_s(self) -> float:
        """Silence after which a pause is reported."""
        return self._pause_windows * WINDOW_S

    @property
    def end_silence_s(self) -> float:
        """Silence after which the turn is declared over (the detector's own delay)."""
        return self._end_windows * WINDOW_S

    def time_current_pause(self, silence_s: float) -> None:
        """Adjust just this pause. A resumed voice restores the normal end delay."""
        if self._paused:
            self._end_windows = max(self._pause_windows + 1, round(silence_s / WINDOW_S))

    def restore_pause_timing(self) -> None:
        """End a previously extended pause no sooner than the next detector window."""
        if self._paused:
            self._end_windows = max(self._normal_end_windows, self._silence_run + 1)

    @property
    def speaking(self) -> bool:
        """Speech has started and the turn has not ended (a pause still counts as speaking)."""
        return self._speaking

    def push(self, pcm: bytes) -> list[VadEvent]:
        """Feed any amount of s16le audio; returns the events it completed."""
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        self._pending = np.concatenate([self._pending, samples])
        events: list[VadEvent] = []
        while len(self._pending) >= WINDOW_SAMPLES:
            window, self._pending = self._pending[:WINDOW_SAMPLES], self._pending[WINDOW_SAMPLES:]
            self._windows_seen += 1
            events.extend(
                self._step(self._score(window.reshape(1, -1)), self._windows_seen * WINDOW_S)
            )
        return events

    def reset(self) -> None:
        """Forget everything heard so far (also the model's memory when it has one)."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._windows_seen = 0
        self._end_windows = self._normal_end_windows
        self._speaking = False
        self._paused = False
        self._speech_run = 0
        self._speech_peak = 0.0
        self._silence_run = 0
        reset_model = getattr(self._score, "reset", None)
        if callable(reset_model):
            reset_model()

    def _step(self, probability: float, at_s: float) -> list[VadEvent]:
        loud = probability >= (self._deactivation if self._speaking else self._activation)
        events: list[VadEvent] = []
        if loud:
            self._end_windows = self._normal_end_windows
            self._silence_run = 0
            self._speech_run += 1
            self._speech_peak = max(self._speech_peak, probability)
            if not self._speaking and self._speech_run >= self._min_speech_windows:
                self._speaking = True
                events.append(VadEvent("start", at_s, probability))
            elif self._paused:
                self._paused = False
                events.append(VadEvent("resume", at_s, probability))
            return events
        self._speech_run = 0
        self._speech_peak = 0.0
        if not self._speaking:
            return events
        self._silence_run += 1
        if self._silence_run == self._pause_windows and not self._paused:
            self._paused = True
            events.append(VadEvent("pause", at_s, probability))
        if self._silence_run >= self._end_windows:
            self._speaking = False
            self._paused = False
            self._silence_run = 0
            events.append(VadEvent("end", at_s, probability))
        return events


def _silero_scorer() -> Callable[[np.ndarray], float]:
    """Silero VAD (``silero.py``), run on the CPU in this process."""
    from .silero import SileroVad

    return SileroVad()  # a callable: (1, 512) float32 -> probability
