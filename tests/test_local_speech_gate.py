"""The speech gate in front of Gemini Live: Google hears silence until a person talks."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from cadence.local.speech_gate import (
    CLOSE_WINDOWS,
    ONSET_WINDOWS,
    WINDOW_BYTES,
    SpeechGate,
)


def scripted(probabilities: list[float]) -> SpeechGate:
    """A gate whose 'Silero' answers the given probabilities, one per 32 ms window."""
    feed: Iterator[float] = iter(probabilities)

    def score(_: np.ndarray) -> float:
        return next(feed)

    return SpeechGate(score)


def window(value: int) -> bytes:
    return np.full(WINDOW_BYTES // 2, value, dtype=np.int16).tobytes()


def test_a_cough_never_reaches_google() -> None:
    gate = scripted([0.2, 0.95, 0.95, 0.3, 0.95, 0.1, 0.1, 0.95, 0.2])  # bursts, no run
    sent = []
    for i in range(9):
        result = gate.feed(window(i + 1), dot_speaking=True)
        assert not result.opened
        sent.extend(result.audio)
    assert sent == [bytes(WINDOW_BYTES)] * 9  # silence, as long as the audio


def test_speech_opens_the_gate_with_its_first_syllable() -> None:
    gate = scripted([0.1, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])
    results = [gate.feed(window(i + 1), dot_speaking=True) for i in range(7)]
    opened = [i for i, r in enumerate(results) if r.opened]
    assert opened == [5]  # 5 of 6 at >= 0.9 while Dot speaks: the sixth window (~190 ms)
    assert results[5].audio == [window(i + 1) for i in range(6)]  # the onset goes too
    assert results[6].audio == [window(7)]  # then live


def test_while_dot_is_silent_the_gate_opens_sooner() -> None:
    gate = scripted([0.9, 0.9, 0.9, 0.9])
    results = [gate.feed(window(1), dot_speaking=False) for _ in range(4)]
    assert [r.opened for r in results] == [False, False, False, True]


def test_the_gate_closes_after_400_ms_without_speech() -> None:
    gate = scripted([0.95] * 5 + [0.1] * CLOSE_WINDOWS)
    results = [gate.feed(window(1), dot_speaking=False) for _ in range(5 + CLOSE_WINDOWS)]
    assert results[3].opened
    assert [r.closed for r in results[5:]] == [False] * (CLOSE_WINDOWS - 1) + [True]
    assert not gate.open


def test_frames_of_any_size_are_scored_in_whole_windows() -> None:
    gate = scripted([0.1, 0.1])
    first = gate.feed(window(1)[:640], dot_speaking=False)  # a 20 ms page frame
    assert first.audio == []  # held until a window is full
    second = gate.feed(window(1)[640:] + window(2)[:640], dot_speaking=False)
    assert second.audio == [bytes(WINDOW_BYTES)]


def test_the_onset_is_at_most_320_ms() -> None:
    gate = scripted([0.1] * 20 + [0.95] * 4)
    results = [gate.feed(window(1), dot_speaking=False) for _ in range(24)]
    assert results[-1].opened
    assert len(results[-1].audio) == ONSET_WINDOWS
