"""Track how fast the user talks so the agent can match their tempo."""

from __future__ import annotations

from enum import StrEnum


class Pace(StrEnum):
    SLOW = "slow"
    NORMAL = "normal"
    FAST = "fast"


class PaceTracker:
    """Exponential moving average of the user's speaking rate in words per second.

    Turns that are too short to measure (a single "yes") are ignored, because they say
    nothing reliable about tempo. Thresholds are per language, since words per second differ
    a lot between, for example, agglutinative and analytic languages.
    """

    def __init__(
        self,
        *,
        fast_wps: float,
        slow_wps: float,
        alpha: float = 0.5,
        min_words: int = 4,
        min_seconds: float = 1.0,
    ) -> None:
        if not 0 < slow_wps < fast_wps:
            raise ValueError("expected 0 < slow_wps < fast_wps")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self._fast = fast_wps
        self._slow = slow_wps
        self._alpha = alpha
        self._min_words = min_words
        self._min_seconds = min_seconds
        self._wps: float | None = None

    @property
    def words_per_second(self) -> float | None:
        return self._wps

    @property
    def pace(self) -> Pace:
        if self._wps is None:
            return Pace.NORMAL
        if self._wps >= self._fast:
            return Pace.FAST
        if self._wps <= self._slow:
            return Pace.SLOW
        return Pace.NORMAL

    def observe(self, words: int, speaking_seconds: float) -> None:
        if words < self._min_words or speaking_seconds < self._min_seconds:
            return
        rate = words / speaking_seconds
        self._wps = (
            rate if self._wps is None else self._alpha * rate + (1 - self._alpha) * self._wps
        )
