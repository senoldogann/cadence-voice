"""Output actions of the conversation core.

The core never speaks. It *decides*, and an adapter carries the decision out: plays the clip,
says the filler, injects the instruction into the model context.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, ClassVar

from .markers import MarkerFunction
from .pace import Pace


@dataclass(frozen=True, slots=True)
class Backchannel:
    """A quiet acknowledgement ("mm-hmm") played while the user keeps the floor."""

    t: float
    text: str
    function: MarkerFunction
    kind: ClassVar[str] = "backchannel"


@dataclass(frozen=True, slots=True)
class Filler:
    """A short spoken opener ("let me see") that covers a slow reply."""

    t: float
    text: str
    function: MarkerFunction
    kind: ClassVar[str] = "filler"


@dataclass(frozen=True, slots=True)
class Opener:
    """A very short sound ("hmm") played from memory the moment the user's turn ends, so that
    the caller hears that they were understood while the real answer is still being prepared.
    Unlike a ``Filler`` it is not queued in front of the answer: it never delays it."""

    t: float
    text: str
    function: MarkerFunction
    kind: ClassVar[str] = "opener"


@dataclass(frozen=True, slots=True)
class Takeover:
    """Politely take the floor from a user who has been talking for too long."""

    t: float
    text: str
    instruction: str
    kind: ClassVar[str] = "takeover"


@dataclass(frozen=True, slots=True)
class ContextNote:
    """An instruction to add to the model context for the next reply only.

    ``topic`` is ``"resume"``: return to a point the user interrupted.
    """

    t: float
    topic: str
    text: str
    kind: ClassVar[str] = "context_note"


@dataclass(frozen=True, slots=True)
class PaceChanged:
    """The user's speaking pace moved to another class; the agent's style should follow.

    ``hint`` is the style instruction for the new pace (empty for ``NORMAL``). It is announced
    only when the class *changes*, so that it can live in the agent's instructions instead of
    being re-injected into every turn's context (which would defeat preemptive generation).
    """

    t: float
    pace: Pace
    hint: str
    kind: ClassVar[str] = "pace_changed"


Action = Backchannel | Filler | Opener | Takeover | ContextNote | PaceChanged


def action_to_dict(action: Action) -> dict[str, Any]:
    data = asdict(action)
    for key, value in data.items():
        if isinstance(value, Enum):
            data[key] = value.value
    return {"type": action.kind, **data}
