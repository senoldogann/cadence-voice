"""What a discourse marker is *for*, and a picker that never sounds like a loop.

The phrases themselves live in ``cadence.locales``. This module only knows the functions a
marker can serve, following the usual split of the discourse-marker literature:
keeping the speaker going, showing empathy or interest, buying thinking time, and taking
the floor.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Mapping, Sequence
from enum import StrEnum


class MarkerFunction(StrEnum):
    CONTINUE = "continue"  # "go on, I'm listening"; the speaker keeps the floor
    EMPATHY = "empathy"  # a reaction to bad or heavy news
    INTEREST = "interest"  # a reaction to surprising or good news
    THINKING = "thinking"  # buys time while the reply is prepared
    OPENER = "opener"  # a short sound at the end of the turn: "heard you, answer coming"
    TAKEOVER = "takeover"  # politely taking the floor


#: Functions that are played quietly *while the user is still talking*.
BACKCHANNEL_FUNCTIONS: tuple[MarkerFunction, ...] = (
    MarkerFunction.CONTINUE,
    MarkerFunction.EMPATHY,
    MarkerFunction.INTEREST,
)

#: Functions whose phrases are rendered to audio once and played from memory, because waiting for
#: a synthesis would take as long as the sound is worth.
PRERENDERED_FUNCTIONS: tuple[MarkerFunction, ...] = (*BACKCHANNEL_FUNCTIONS, MarkerFunction.OPENER)


class MarkerPicker:
    """Chooses a phrase for a function without repeating recent ones.

    Repeating the same "mm-hmm" is the quickest way to sound like a machine, so the picker
    remembers the last ``memory`` choices per function and avoids them while it can. The memory
    is capped at half the pool: with four phrases and a memory of three, only one phrase would
    ever be left to choose and the "random" pick would turn into a fixed cycle.
    """

    def __init__(
        self,
        markers: Mapping[MarkerFunction, Sequence[str]],
        *,
        seed: int | None = None,
        memory: int = 3,
    ) -> None:
        missing = [f.value for f in MarkerFunction if not markers.get(f)]
        if missing:
            raise ValueError(f"no phrases for marker functions: {missing}")
        self._pools = {f: tuple(markers[f]) for f in MarkerFunction}
        self._rng = random.Random(seed)
        self._recent: dict[MarkerFunction, deque[str]] = {
            f: deque(maxlen=min(memory, max(1, len(self._pools[f]) // 2))) for f in MarkerFunction
        }

    def phrases(self, function: MarkerFunction) -> tuple[str, ...]:
        return self._pools[function]

    def pick(self, function: MarkerFunction) -> str:
        pool = self._pools[function]
        recent = self._recent[function]
        candidates = [m for m in pool if m not in recent]
        if not candidates:  # pool smaller than the memory: at least never repeat back to back
            last = recent[-1] if recent else None
            candidates = [m for m in pool if m != last] or list(pool)
        choice = self._rng.choice(candidates)
        recent.append(choice)
        return choice
