"""The speech detector's hysteresis, with scripted probabilities instead of the model."""

import numpy as np
import pytest

from cadence.local.vad import WINDOW_S, WINDOW_SAMPLES, SpeechDetector


def run(probabilities, **options):
    """Feed one window per probability; returns [(kind, windows elapsed)]."""
    scripted = iter(probabilities)
    detector = SpeechDetector(lambda window: next(scripted), **options)
    events = []
    silence = np.zeros(WINDOW_SAMPLES, dtype=np.int16).tobytes()
    for _ in probabilities:
        events.extend(detector.push(silence))
    return [(event.kind, round(event.at_s / WINDOW_S)) for event in events]


def test_silence_makes_no_events():
    assert run([0.0] * 50) == []


def test_speech_starts_after_two_windows_in_a_row_not_after_one_click():
    assert run([0.9, 0.0, 0.0]) == []
    assert run([0.9, 0.9, 0.0]) == [("start", 2)]


def test_a_pause_comes_before_the_end_and_both_follow_the_silence():
    events = run([0.9, 0.9] + [0.0] * 12, pause_s=0.16, end_s=0.32)
    assert events == [("start", 2), ("pause", 7), ("end", 12)]


def test_speech_resuming_after_a_pause_cancels_the_end():
    events = run([0.9, 0.9] + [0.0] * 6 + [0.9] + [0.0] * 12, pause_s=0.16, end_s=0.32)
    assert [kind for kind, _ in events] == ["start", "pause", "resume", "pause", "end"]


def test_hysteresis_keeps_a_wavering_voice_as_one_stretch_of_speech():
    wavering = [0.9, 0.9] + [0.4, 0.45, 0.4, 0.38] * 3  # below activation, above deactivation
    assert run(wavering + [0.0] * 12) == [("start", 2), ("pause", 19), ("end", 24)]


def test_audio_of_any_chunk_size_gives_the_same_events():
    probabilities = [0.9] * 4 + [0.0] * 12
    scripted = iter(probabilities * 2)
    detector = SpeechDetector(lambda window: next(scripted))
    audio = np.zeros(WINDOW_SAMPLES * 16, dtype=np.int16).tobytes()
    whole = detector.push(audio)
    detector = SpeechDetector(lambda window: next(scripted))
    pieces = []
    for start in range(0, len(audio), 700):  # not a multiple of a window
        pieces.extend(detector.push(audio[start : start + 700]))
    assert [(e.kind, e.at_s) for e in pieces] == [(e.kind, e.at_s) for e in whole]


def test_reset_forgets_a_turn_in_progress():
    scripted = iter([0.9, 0.9, 0.0, 0.0])
    detector = SpeechDetector(lambda window: next(scripted))
    detector.push(np.zeros(WINDOW_SAMPLES * 2, dtype=np.int16).tobytes())
    assert detector.speaking
    detector.reset()
    assert not detector.speaking


@pytest.mark.parametrize(
    "options",
    [{"activation": 0.3, "deactivation": 0.5}, {"pause_s": 0.4, "end_s": 0.2}, {"deactivation": 0}],
)
def test_nonsense_settings_are_refused(options):
    with pytest.raises(ValueError, match="need"):
        SpeechDetector(lambda window: 0.0, **options)


def test_the_real_model_hears_no_speech_in_silence():
    detector = SpeechDetector()
    assert detector.push(np.zeros(16_000, dtype=np.int16).tobytes()) == []
