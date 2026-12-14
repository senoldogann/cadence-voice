"""The conversation core: events in, actions out.

``TurnCoordinator`` owns the small amount of state that conversational behavior needs (when the
user took the floor, how many backchannels this turn, what the agent was saying when it was cut
off, how fast replies have been) and delegates every judgment to ``cadence.policy``.

It is deterministic and framework-free. The same event stream (and, for the choice among
equivalent phrases, the same picker seed) always yields the same actions, which is what lets a
recorded production session become a regression test.
"""

from __future__ import annotations

import copy
import logging
import math
import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import assert_never

from . import policy
from .actions import Action, Backchannel, ContextNote, Filler, Opener, PaceChanged, Takeover
from .events import (
    AgentSpeechInterrupted,
    AgentStateChanged,
    Event,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTranscript,
    UserTurnCommitted,
    UserTurnLimitExceeded,
)
from .locales import listening_for
from .locales.base import Locale
from .locales.live import Listening
from .markers import MarkerFunction, MarkerPicker
from .pace import Pace, PaceTracker
from .settings import Settings

log = logging.getLogger("cadence.coordinator")

Observer = Callable[[Event, list[Action]], None]

_ROOM_FOLLOWUP_S = 8.0
_SENTENCE_END = (".", "!", "?", "…")
_CLAUSE_WINDOW_WORDS = 14  # only the most recent words describe the clause being spoken


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """One decision the core took, including the decisions *not* to act."""

    t: float
    decision: str  # "backchannel" | "filler" | "opener" | "resume" | "pace" | "takeover"
    reason: str
    acted: bool


#: A count of turns large enough to mean "never": no cooldown applies.
_NEVER = 1_000_000


class TurnCoordinator:
    def __init__(
        self,
        cfg: Settings,
        locale: Locale,
        picker: MarkerPicker | None = None,
        *,
        observer: Observer | None = None,
        trace_size: int = 500,
        backchannel_audio_ready: bool = True,
        listening: Listening | None = None,
    ) -> None:
        self._cfg = cfg
        self._locale = locale
        # The adapter passes its own when a host changed them (the assistant's name).
        self._listening = listening or listening_for(locale)
        self._picker = picker or MarkerPicker(locale.markers)
        self._observer = observer
        self._pace = PaceTracker(fast_wps=locale.pace_fast_wps, slow_wps=locale.pace_slow_wps)
        self._announced_pace = Pace.NORMAL
        self._latencies_s: deque[float] = deque(maxlen=cfg.latency_window)
        self.trace: deque[TraceEntry] = deque(maxlen=trace_size)
        #: The adapter flips this once the backchannel clips are rendered. While ``False`` no
        #: backchannel is decided, so no budget is spent on a sound the user would never hear.
        self.backchannel_audio_ready = backchannel_audio_ready

        self._room_until = -math.inf
        self._agent_speaking = False
        self._turn_started_at: float | None = None  # first speech of the turn (floor held since)
        self._segment_started_at: float | None = None  # start of the current stretch of speech
        self._turn_speech_s = 0.0  # time spent speaking this turn, pauses between segments excluded
        self._last_speech_ended_at: float | None = None
        self._clause_words: list[str] = []
        self._side_talk = False
        self._backchannels_this_turn = 0
        self._last_backchannel_at: float | None = None
        self._takeover_taken = False
        self._interrupted_text: str | None = None
        self._turns_since_opener = _NEVER  # turns committed since a filler or opener was used

    @property
    def picker(self) -> MarkerPicker:
        return self._picker

    def aside_reason(self, t: float, text: str) -> str | None:
        """Keep short ambiguous follow-ups with the last listener for a bounded time."""
        if self._listening.calls_someone_else(text) or self._listening.room_request(text):
            return "side_talk"
        if t <= self._room_until and self._listening.room_followup(text):
            return "room_followup"
        return None

    def stay_silent(self, t: float, text: str) -> bool:
        return self._listening.requests_silence(text) or self.aside_reason(t, text) is not None

    def preview_pace_hint(self, t: float, text: str) -> str | None:
        """Predict the pace hint if speech ended at t without recording a measurement.

        The live tracker, interruption, marker picker and decision trace must stay untouched
        until the final words arrive. None means keep the current hint, "" clears it.
        """
        seconds = self._turn_speech_s
        if self._segment_started_at is not None:
            seconds += max(0.0, t - self._segment_started_at)
        projected = copy.copy(self._pace)
        projected.observe(len(self._locale.tokens(text)), seconds)
        if self._pace_change(projected).act:
            return self._locale.pace_hints[projected.pace]
        return None

    def _pace_change(self, tracker: PaceTracker) -> policy.Verdict:
        return policy.decide_pace_change(
            tracker.pace, self._announced_pace, tracker.words_per_second is not None, self._cfg
        )

    def expected_latency_s(self) -> float | None:
        """Median of recent reply latencies; ``None`` until two replies have been measured."""
        if len(self._latencies_s) < 2:
            return None
        return statistics.median(self._latencies_s)

    def handle(self, event: Event) -> list[Action]:
        actions = self._dispatch(event)
        if self._observer is not None:
            try:
                self._observer(event, actions)
            except Exception:  # a broken recorder must never silence the conversation
                log.exception("session observer failed; the conversation continues")
        return actions

    # ------------------------------------------------------------------ dispatch

    def _dispatch(self, event: Event) -> list[Action]:
        match event:
            case UserSpeechStarted(t=t):
                if self._turn_started_at is None or self._previous_turn_is_stale(t):
                    self._start_new_turn(t)
                if self._segment_started_at is None:
                    self._segment_started_at = t
                return []
            case UserSpeechEnded(t=t):
                self._last_speech_ended_at = t
                if self._segment_started_at is not None:
                    self._turn_speech_s += max(0.0, t - self._segment_started_at)
                    self._segment_started_at = None
                return []
            case UserTranscript(t=t, text=text, final=True):
                return self._on_final_segment(t, text)
            case UserTranscript():
                return []
            case UserTurnCommitted(t=t, text=text):
                return self._on_turn_committed(t, text)
            case UserTurnLimitExceeded(t=t, transcript=transcript):
                return self._on_turn_limit(t, transcript)
            case AgentStateChanged(state=state):
                self._agent_speaking = state == "speaking"
                if self._agent_speaking:
                    self._takeover_taken = False  # the framework restarts its limit counters here
                return []
            case AgentSpeechInterrupted(spoken_text=spoken):
                self._interrupted_text = spoken
                return []
            case ReplyLatencyMeasured(latency_ms=latency_ms):
                self._latencies_s.append(latency_ms / 1000)
                return []
            case _:
                assert_never(event)

    # ------------------------------------------------------------------ handlers

    def _on_final_segment(self, t: float, text: str) -> list[Action]:
        """A final STT segment is a backchannel opportunity only while the user holds the floor.

        Once VAD says the user went quiet the turn is probably over and a reply is on its way,
        so a "mm-hmm" now would collide with it. Segments are accumulated up to the end of the
        sentence, so a question split over two segments is recognised by its later words.
        """
        if self._segment_started_at is None:
            self._trace(t, "backchannel", "user_quiet", acted=False)
            return []
        clause = self._extend_clause(text)
        listening = self._listening
        if listening.requests_silence(text):
            self._trace(t, "backchannel", "quiet_requested", acted=False)
            return []
        if listening.names_assistant(text):
            self._room_until = -math.inf
            self._side_talk = False
        elif t <= self._room_until and listening.room_followup(clause):
            self._clause_words.clear()
            self._trace(t, "backchannel", "room_followup", acted=False)
            return []
        elif listening.withhold_ack(text) or listening.withhold_ack(clause):
            self._side_talk = True
        if self._side_talk:
            self._clause_words.clear()
            self._trace(t, "backchannel", "side_talk", acted=False)
            return []
        held_for = 0.0 if self._turn_started_at is None else t - self._turn_started_at
        since_last = (
            math.inf if self._last_backchannel_at is None else t - self._last_backchannel_at
        )
        decision = policy.decide_backchannel(
            policy.BackchannelContext(
                user_speaking_for_s=held_for,
                since_last_backchannel_s=since_last,
                backchannels_this_turn=self._backchannels_this_turn,
                agent_speaking=self._agent_speaking,
                clause_text=clause,
                segment_text=text,
            ),
            self._cfg,
            self._locale,
        )
        if text.rstrip().endswith(_SENTENCE_END) or decision.reason == "question":
            self._clause_words.clear()  # the sentence is closed; what follows is a new one
        if decision.function is None:
            self._trace(t, "backchannel", decision.reason, acted=False)
            return []
        if not self.backchannel_audio_ready:
            self._trace(t, "backchannel", "no_audio", acted=False)
            return []
        self._trace(t, "backchannel", decision.reason, acted=True)
        self._clause_words.clear()
        self._backchannels_this_turn += 1
        self._last_backchannel_at = t
        return [Backchannel(t, self._picker.pick(decision.function), decision.function)]

    def _on_turn_committed(self, t: float, text: str) -> list[Action]:
        listening = self._listening
        if listening.requests_silence(text):
            self._trace(t, "opener", "quiet_requested", acted=False)
            self._interrupted_text = None
            self._start_new_turn(None)
            return []
        reason = self.aside_reason(t, text)
        if reason is not None:
            if reason == "side_talk":
                self._room_until = t + _ROOM_FOLLOWUP_S
            self._trace(t, "opener", reason, acted=False)
            self._start_new_turn(None)
            return []
        self._room_until = -math.inf
        actions: list[Action] = []

        filler = policy.decide_filler(text, self.expected_latency_s(), self._cfg, self._locale)
        self._trace(t, "filler", filler.reason, acted=filler.act)
        if filler.function is not None:
            actions.append(Filler(t, self._picker.pick(filler.function), filler.function))
            self._turns_since_opener = 0
            self._trace(t, "opener", "filler_instead", acted=False)
        else:
            opener = policy.decide_opener(
                text,
                self.expected_latency_s(),
                self._turns_since_opener,
                self.backchannel_audio_ready,
                self._cfg,
                self._locale,
            )
            self._trace(t, "opener", opener.reason, acted=opener.act)
            if opener.function is not None:
                actions.append(Opener(t, self._picker.pick(opener.function), opener.function))
                self._turns_since_opener = 0
            else:
                self._turns_since_opener = min(self._turns_since_opener + 1, _NEVER)

        resume = policy.decide_resume(self._interrupted_text, self._cfg)
        self._trace(t, "resume", resume.reason, acted=resume.text is not None)
        if resume.text is not None:
            note = self._locale.resume_instruction.format(text=resume.text)
            actions.append(ContextNote(t, "resume", note))

        self._observe_pace(text)
        pace = self._pace_change(self._pace)
        self._trace(t, "pace", pace.reason, acted=pace.act)
        if pace.act:
            self._announced_pace = self._pace.pace
            actions.append(
                PaceChanged(t, self._pace.pace, self._locale.pace_hints[self._pace.pace])
            )

        self._interrupted_text = None
        self._start_new_turn(None)
        return actions

    def _on_turn_limit(self, t: float, transcript: str) -> list[Action]:
        if self._side_talk or self._listening.withhold_ack(transcript):
            self._trace(t, "takeover", "side_talk", acted=False)
            return []
        verdict = policy.decide_takeover(self._takeover_taken)
        self._trace(t, "takeover", verdict.reason, acted=verdict.act)
        if not verdict.act:
            return []
        self._takeover_taken = True
        phrase = self._picker.pick(MarkerFunction.TAKEOVER)
        return [Takeover(t, phrase, self._locale.takeover_instruction)]

    # ------------------------------------------------------------------ helpers

    def _extend_clause(self, text: str) -> str:
        self._clause_words.extend(text.split())
        del self._clause_words[:-_CLAUSE_WINDOW_WORDS]
        return " ".join(self._clause_words)

    def _previous_turn_is_stale(self, t: float) -> bool:
        """A turn that never committed (noise, a false start) must not leak into the next one."""
        if self._last_speech_ended_at is None:
            return False
        return t - self._last_speech_ended_at > self._cfg.endpoint_max_delay_s + 1.0

    def _start_new_turn(self, t: float | None) -> None:
        """Reset per-turn state; ``t`` is when the new turn began, ``None`` between turns."""
        self._turn_started_at = t
        self._segment_started_at = None
        self._turn_speech_s = 0.0
        self._last_speech_ended_at = None
        self._clause_words.clear()
        self._side_talk = False
        self._backchannels_this_turn = 0
        self._takeover_taken = False

    def _observe_pace(self, text: str) -> None:
        """Words per second of speech, pauses between segments excluded.

        Approximate: each VAD segment includes the detector's release time (about half a second
        with the default Silero settings), so very short segments read slightly slow.
        """
        self._pace.observe(len(self._locale.tokens(text)), self._turn_speech_s)

    def _trace(self, t: float, decision: str, reason: str, *, acted: bool) -> None:
        self.trace.append(TraceEntry(t, decision, reason, acted))
