import math

import pytest

from cadence import policy
from cadence.locales import ENGLISH, TURKISH
from cadence.markers import MarkerFunction
from cadence.pace import Pace
from cadence.policy import BackchannelContext
from cadence.settings import Settings

CFG = Settings()


def ctx(**overrides):
    base = {
        "user_speaking_for_s": 6.0,
        "since_last_backchannel_s": math.inf,
        "backchannels_this_turn": 0,
        "agent_speaking": False,
        "clause_text": "dün akşam arkadaşımla buluşmaya gittim",
    }
    return BackchannelContext(**{**base, **overrides})


def test_backchannel_fires_at_a_clause_boundary_after_a_long_stretch():
    decision = policy.decide_backchannel(ctx(), CFG, TURKISH)
    assert decision.act
    assert decision.function is MarkerFunction.CONTINUE
    assert decision.reason == "clause_boundary"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"user_speaking_for_s": 1.0}, "too_early"),
        ({"agent_speaking": True}, "agent_speaking"),
        ({"since_last_backchannel_s": 1.0}, "cooldown"),
        ({"backchannels_this_turn": CFG.backchannel_max_per_turn}, "turn_cap"),
        ({"clause_text": "şey yani"}, "short_clause"),
        ({"clause_text": "bu akşam hava nasıl olacak"}, "question"),
        # a question may start inside the accumulated clause: the latest segment counts too
        (
            {"clause_text": "ve sonra eve döndük ne yapıyorsun", "segment_text": "ne yapıyorsun"},
            "question",
        ),
    ],
)
def test_backchannel_is_withheld_and_says_why(overrides, reason):
    decision = policy.decide_backchannel(ctx(**overrides), CFG, TURKISH)
    assert not decision.act
    assert decision.reason == reason


def test_backchannel_can_be_disabled():
    decision = policy.decide_backchannel(ctx(), Settings(backchannel_enabled=False), TURKISH)
    assert decision.reason == "disabled"


def test_backchannel_kind_follows_the_emotion_of_the_clause():
    bad = policy.decide_backchannel(
        ctx(clause_text="bugün çok kötü bir gün geçirdim"), CFG, TURKISH
    )
    good = policy.decide_backchannel(ctx(clause_text="bugün işte terfi aldım"), CFG, TURKISH)
    mixed = policy.decide_backchannel(
        ctx(clause_text="kötü bir haftaydı ama sonunda terfi aldım"), CFG, TURKISH
    )
    assert bad.function is MarkerFunction.EMPATHY
    assert good.function is MarkerFunction.INTEREST
    assert mixed.function is MarkerFunction.CONTINUE  # mixed feelings: stay neutral


def test_backchannel_works_in_english_too():
    decision = policy.decide_backchannel(
        ctx(clause_text="we drove up to the lake yesterday"), CFG, ENGLISH
    )
    assert decision.function is MarkerFunction.CONTINUE


LONG_ENOUGH = "bana yarınki toplantıyı özetler misin"


@pytest.mark.parametrize(
    ("text", "latency", "reason", "acts"),
    [
        (LONG_ENOUGH, None, "no_latency_history", False),
        (LONG_ENOUGH, 0.4, "fast_enough", False),
        ("evet", 2.0, "short_turn", False),
        ("evet tamam olur peki", 2.0, "acknowledgement", False),
        (LONG_ENOUGH, 2.0, "slow_replies", True),
        (LONG_ENOUGH, 1.2, "fast_enough", False),  # a filler would only delay a 1.2 s answer
    ],
)
def test_filler_depends_on_measured_latency_and_the_turn(text, latency, reason, acts):
    decision = policy.decide_filler(text, latency, CFG, TURKISH)
    assert decision.reason == reason
    assert decision.act is acts
    if acts:
        assert decision.function is MarkerFunction.THINKING


def test_filler_can_be_disabled():
    decision = policy.decide_filler(LONG_ENOUGH, 5.0, Settings(filler_enabled=False), TURKISH)
    assert decision.reason == "disabled"


def test_resume_returns_only_fragments_worth_returning_to():
    long_text = "Randevunuzu perşembe günü saat ikiye aldım ve"
    assert policy.decide_resume(long_text, CFG) == policy.ResumeDecision(long_text, "resume")
    assert policy.decide_resume("  " + long_text + "  ", CFG).text == long_text
    assert policy.decide_resume("tamam", CFG) == policy.ResumeDecision(None, "too_short")
    assert policy.decide_resume("   ", CFG).reason == "no_interruption"
    assert policy.decide_resume(None, CFG).reason == "no_interruption"


@pytest.mark.parametrize(
    ("current", "announced", "measured", "cfg", "act", "reason"),
    [
        (Pace.FAST, Pace.NORMAL, True, CFG, True, "fast"),
        (Pace.SLOW, Pace.FAST, True, CFG, True, "slow"),
        (Pace.NORMAL, Pace.FAST, True, CFG, True, "normal"),
        (Pace.FAST, Pace.FAST, True, CFG, False, "unchanged"),
        (Pace.NORMAL, Pace.NORMAL, False, CFG, False, "no_measurement"),
        (Pace.FAST, Pace.NORMAL, True, Settings(pace_mirroring_enabled=False), False, "disabled"),
    ],
)
def test_pace_is_announced_only_when_the_class_changes(
    current, announced, measured, cfg, act, reason
):
    assert policy.decide_pace_change(current, announced, measured, cfg) == policy.Verdict(
        act, reason
    )


def test_takeover_happens_once_until_the_agent_has_spoken():
    assert policy.decide_takeover(False) == policy.Verdict(True, "taken")
    assert policy.decide_takeover(True) == policy.Verdict(False, "already_taken")


OPENER_ARGS = {"audio_ready": True, "turns_since_opener": 5}


def opener(text=LONG_ENOUGH, latency=None, turns_since_opener=5, audio_ready=True, cfg=CFG):
    return policy.decide_opener(text, latency, turns_since_opener, audio_ready, cfg, TURKISH)


@pytest.mark.parametrize(
    ("kwargs", "reason", "acts"),
    [
        ({}, "cold_start", True),
        ({"latency": 0.3}, "fast_enough", False),
        ({"latency": 0.6}, "slow_enough", True),
        ({"latency": 1.0}, "slow_enough", True),
        ({"text": "evet"}, "short_turn", False),
        ({"text": "evet tamam olur peki"}, "acknowledgement", False),
        ({"turns_since_opener": 0}, "cooldown", False),
        ({"turns_since_opener": 1}, "cold_start", True),
        ({"audio_ready": False}, "clips_not_ready", False),
    ],
)
def test_opener_needs_a_turn_worth_answering_a_late_answer_and_a_turn_of_rest(kwargs, reason, acts):
    decision = opener(**kwargs)
    assert decision.reason == reason
    assert decision.act is acts
    if acts:
        assert decision.function is MarkerFunction.OPENER


def test_opener_can_be_disabled():
    assert opener(cfg=Settings(opener_enabled=False)).reason == "disabled"


def test_a_cooldown_of_zero_allows_an_opener_on_every_turn():
    cfg = Settings(opener_cooldown_turns=0)
    assert opener(turns_since_opener=0, cfg=cfg).act is True


def test_opener_threshold_follows_the_setting():
    cfg = Settings(opener_latency_trigger_s=1.5)
    assert opener(latency=1.0, cfg=cfg).reason == "fast_enough"
