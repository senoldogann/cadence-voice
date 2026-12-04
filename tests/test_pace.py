import pytest

from cadence.pace import Pace, PaceTracker


def tracker(**kw):
    return PaceTracker(fast_wps=3.0, slow_wps=1.5, **kw)


def test_pace_is_normal_until_something_is_observed():
    t = tracker()
    assert t.pace is Pace.NORMAL
    assert t.words_per_second is None


@pytest.mark.parametrize(
    ("words", "seconds", "expected"),
    [(20, 5.0, Pace.FAST), (7, 5.0, Pace.SLOW), (11, 5.0, Pace.NORMAL)],
)
def test_pace_classes(words, seconds, expected):
    t = tracker()
    t.observe(words, seconds)
    assert t.pace is expected


def test_turns_too_short_to_measure_are_ignored():
    t = tracker()
    t.observe(2, 0.4)
    t.observe(30, 0.5)
    assert t.words_per_second is None


def test_moving_average_follows_a_change_of_tempo_but_does_not_flap():
    t = tracker(alpha=0.5)
    t.observe(20, 5.0)  # 4 wps
    t.observe(10, 5.0)  # 2 wps -> average 3.0 (still fast)
    assert t.pace is Pace.FAST
    t.observe(10, 5.0)  # 2 wps -> average 2.5
    assert t.pace is Pace.NORMAL


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="slow_wps"):
        PaceTracker(fast_wps=1.0, slow_wps=2.0)
    with pytest.raises(ValueError, match="alpha"):
        PaceTracker(fast_wps=3.0, slow_wps=1.0, alpha=0)
