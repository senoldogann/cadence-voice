"""Input events of the conversation core.

An adapter (LiveKit, a test, a replayed recording) translates what it observes into these
plain, immutable records. Timestamps ``t`` are seconds on any monotonic-enough clock; the core
only ever subtracts them. Events round-trip through JSON so that a real session can be
recorded and replayed as a regression test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, ClassVar

Json = dict[str, Any]


@dataclass(frozen=True, slots=True)
class UserSpeechStarted:
    """Voice activity began (the user starts or resumes talking)."""

    t: float
    kind: ClassVar[str] = "user_speech_started"


@dataclass(frozen=True, slots=True)
class UserSpeechEnded:
    """Voice activity stopped. The turn may or may not be over yet."""

    t: float
    kind: ClassVar[str] = "user_speech_ended"


@dataclass(frozen=True, slots=True)
class UserTranscript:
    """A transcript segment. ``final`` is the speech-to-text engine's own flag, passed through
    untouched; whether it is a good moment to react is the core's decision, not the adapter's."""

    t: float
    text: str
    final: bool
    kind: ClassVar[str] = "user_transcript"


@dataclass(frozen=True, slots=True)
class UserTurnCommitted:
    """The end of the user's turn was decided; a reply is about to be generated."""

    t: float
    text: str
    kind: ClassVar[str] = "user_turn_committed"


@dataclass(frozen=True, slots=True)
class UserTurnLimitExceeded:
    """The user has held the floor for too long without the agent speaking.

    ``transcript`` is what the user has said in the current, not yet committed turn.
    """

    t: float
    transcript: str = ""
    kind: ClassVar[str] = "user_turn_limit_exceeded"


@dataclass(frozen=True, slots=True)
class AgentStateChanged:
    """The agent state machine moved (``speaking``, ``thinking``, ``listening``, ...)."""

    t: float
    state: str
    kind: ClassVar[str] = "agent_state_changed"


@dataclass(frozen=True, slots=True)
class AgentSpeechInterrupted:
    """The user cut the agent off. ``spoken_text`` is what had been said so far."""

    t: float
    spoken_text: str
    kind: ClassVar[str] = "agent_speech_interrupted"


@dataclass(frozen=True, slots=True)
class ReplyLatencyMeasured:
    """End of user speech -> first agent audio, for one completed reply."""

    t: float
    latency_ms: float
    kind: ClassVar[str] = "reply_latency_measured"


Event = (
    UserSpeechStarted
    | UserSpeechEnded
    | UserTranscript
    | UserTurnCommitted
    | UserTurnLimitExceeded
    | AgentStateChanged
    | AgentSpeechInterrupted
    | ReplyLatencyMeasured
)

_EVENT_TYPES: dict[str, type[Any]] = {
    cls.kind: cls
    for cls in (
        UserSpeechStarted,
        UserSpeechEnded,
        UserTranscript,
        UserTurnCommitted,
        UserTurnLimitExceeded,
        AgentStateChanged,
        AgentSpeechInterrupted,
        ReplyLatencyMeasured,
    )
}


def event_to_dict(event: Event) -> Json:
    return {"type": event.kind, **asdict(event)}


def event_from_dict(data: Json) -> Event:
    """Rebuild an event from ``event_to_dict`` output; raises ``ValueError`` on bad input."""
    try:
        cls = _EVENT_TYPES[data["type"]]
    except KeyError as exc:
        raise ValueError(f"unknown or missing event type in {data!r}") from exc
    payload = {k: v for k, v in data.items() if k != "type"}
    try:
        event: Event = cls(**payload)
    except TypeError as exc:
        raise ValueError(f"bad fields for event {data['type']!r}: {exc}") from exc
    return event
