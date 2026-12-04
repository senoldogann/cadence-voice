"""The decisions: *whether* and *which*. Pure functions, no I/O, no clock.

Every decision returns its reason as well as its verdict. That is what makes the behavior
explainable in logs and assertable in the replay scenarios ("why did it stay silent here?").
"""

from __future__ import annotations

from dataclasses import dataclass

from .locales.base import Locale
from .markers import MarkerFunction
from .pace import Pace
from .settings import Settings


@dataclass(frozen=True, slots=True)
class Decision:
    """A choice of marker function (or none), with the reason for it."""

    function: MarkerFunction | None
    reason: str

    @property
    def act(self) -> bool:
        return self.function is not None


@dataclass(frozen=True, slots=True)
class Verdict:
    """A yes/no decision with the reason for it."""

    act: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ResumeDecision:
    """``text`` is the interrupted fragment worth returning to, or ``None``."""

    text: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class BackchannelContext:
    user_speaking_for_s: float  # how long the user has held the floor this turn
    since_last_backchannel_s: float  # ``math.inf`` when there has been none
    backchannels_this_turn: int
    agent_speaking: bool
    clause_text: str  # the clause that just ended, accumulated across STT segments
    segment_text: str = ""  # only the latest STT segment (a question can start inside the clause)


def decide_backchannel(ctx: BackchannelContext, cfg: Settings, locale: Locale) -> Decision:
    """Is this a good moment for a quiet "mm-hmm", and which kind?

    A backchannel is right only at a clause boundary, after the user has talked for a while,
    rarely, while the agent itself is silent, and never after a question (the user is then
    waiting for an answer, not for encouragement).
    """
    if not cfg.backchannel_enabled:
        return Decision(None, "disabled")
    if ctx.agent_speaking:
        return Decision(None, "agent_speaking")
    if ctx.user_speaking_for_s < cfg.backchannel_min_speech_s:
        return Decision(None, "too_early")
    if ctx.backchannels_this_turn >= cfg.backchannel_max_per_turn:
        return Decision(None, "turn_cap")
    if ctx.since_last_backchannel_s < cfg.backchannel_cooldown_s:
        return Decision(None, "cooldown")
    if len(locale.tokens(ctx.clause_text)) < cfg.backchannel_min_clause_words:
        return Decision(None, "short_clause")
    if locale.is_question(ctx.clause_text) or locale.is_question(ctx.segment_text):
        return Decision(None, "question")
    negative = locale.has_negative_cue(ctx.clause_text)
    positive = locale.has_positive_cue(ctx.clause_text)
    if negative and not positive:
        return Decision(MarkerFunction.EMPATHY, "negative_cue")
    if positive and not negative:
        return Decision(MarkerFunction.INTEREST, "positive_cue")
    return Decision(MarkerFunction.CONTINUE, "clause_boundary")


def decide_filler(
    user_text: str, expected_latency_s: float | None, cfg: Settings, locale: Locale
) -> Decision:
    """Should the agent open with a filler because the real answer will be late?

    Fillers are not decoration. Used on every turn they *add* time before the answer; used
    only while replies are measurably slow they remove awkward silence. So the decision rests
    on the recent measured reply latency, not on the wording alone.
    """
    if not cfg.filler_enabled:
        return Decision(None, "disabled")
    if expected_latency_s is None:
        return Decision(None, "no_latency_history")
    if len(locale.tokens(user_text)) < cfg.filler_min_user_words:
        return Decision(None, "short_turn")
    if locale.is_acknowledgement(user_text):
        return Decision(None, "acknowledgement")
    if expected_latency_s < cfg.filler_latency_trigger_s:
        return Decision(None, "fast_enough")
    return Decision(MarkerFunction.THINKING, "slow_replies")


def decide_opener(
    user_text: str,
    expected_latency_s: float | None,
    turns_since_opener: int,
    audio_ready: bool,
    cfg: Settings,
    locale: Locale,
) -> Decision:
    """Should a very short "hmm" sound the moment the user's turn ends?

    Between the end of a human turn and the answer, people leave about 200 ms and often start
    with a small sound; an agent's answer takes a second. The opener is the cheap bridge: a
    clip played from memory that never queues in front of the answer (a filler does). Used on
    every turn it would be a tic, so it needs a turn that deserves an answer, an answer that
    will be late, and a turn without one before it.
    """
    if not cfg.opener_enabled:
        return Decision(None, "disabled")
    if not audio_ready:
        return Decision(None, "clips_not_ready")
    if len(locale.tokens(user_text)) < cfg.opener_min_user_words:
        return Decision(None, "short_turn")
    if locale.is_acknowledgement(user_text):
        return Decision(None, "acknowledgement")
    if turns_since_opener < cfg.opener_cooldown_turns:
        return Decision(None, "cooldown")
    if expected_latency_s is None:
        return Decision(MarkerFunction.OPENER, "cold_start")  # the first replies are the slowest
    if expected_latency_s < cfg.opener_latency_trigger_s:
        return Decision(None, "fast_enough")
    return Decision(MarkerFunction.OPENER, "slow_enough")


def decide_resume(interrupted_text: str | None, cfg: Settings) -> ResumeDecision:
    """The interrupted fragment worth returning to, or why there is none."""
    if not interrupted_text or not interrupted_text.strip():
        return ResumeDecision(None, "no_interruption")
    text = interrupted_text.strip()
    if len(text) < cfg.resume_min_chars:
        return ResumeDecision(None, "too_short")
    return ResumeDecision(text, "resume")


def decide_pace_change(current: Pace, announced: Pace, measured: bool, cfg: Settings) -> Verdict:
    """Announce a pace only when its class differs from the one the agent already follows."""
    if not cfg.pace_mirroring_enabled:
        return Verdict(False, "disabled")
    if not measured:
        return Verdict(False, "no_measurement")
    if current is announced:
        return Verdict(False, "unchanged")
    return Verdict(True, current.value)


def decide_takeover(already_taken: bool) -> Verdict:
    """Take the floor at most once per user turn, however often the limit event repeats."""
    if already_taken:
        return Verdict(False, "already_taken")
    return Verdict(True, "taken")
