from cadence.actions import Backchannel, ContextNote, Filler, PaceChanged, Takeover
from cadence.coordinator import TurnCoordinator
from cadence.events import (
    AgentSpeechInterrupted,
    AgentStateChanged,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTranscript,
    UserTurnCommitted,
    UserTurnLimitExceeded,
)
from cadence.locales import ENGLISH, TURKISH
from cadence.markers import MarkerFunction, MarkerPicker
from cadence.pace import Pace
from cadence.settings import Settings

CLAUSE = "dün akşam arkadaşımla buluşmaya gittim"


def make(cfg=None, locale=TURKISH, **kw):
    cfg = cfg or Settings()
    return TurnCoordinator(cfg, locale, MarkerPicker(locale.markers, seed=1), **kw)


def feed(coordinator, *events):
    actions = []
    for event in events:
        actions.extend(coordinator.handle(event))
    return actions


def reasons(coordinator, decision):
    return [e.reason for e in coordinator.trace if e.decision == decision]


def test_partial_transcripts_never_trigger_a_backchannel():
    c = make()
    actions = feed(c, UserSpeechStarted(0.0), UserTranscript(6.0, "dün akşam işten çıkınca", False))
    assert actions == []
    assert not c.trace


def test_final_segment_after_vad_closed_the_segment_is_not_a_boundary():
    c = make()
    actions = feed(
        c, UserSpeechStarted(0.0), UserSpeechEnded(5.0), UserTranscript(5.2, CLAUSE, True)
    )
    assert actions == []
    assert reasons(c, "backchannel") == ["user_quiet"]


def test_backchannel_phrase_belongs_to_the_decided_function():
    c = make()
    actions = feed(
        c, UserSpeechStarted(0.0), UserTranscript(5.0, "bugün çok kötü bir gün geçirdim", True)
    )
    assert isinstance(actions[0], Backchannel)
    assert actions[0].function is MarkerFunction.EMPATHY
    assert actions[0].text in TURKISH.markers[MarkerFunction.EMPATHY]


def test_short_segments_are_accumulated_into_one_clause():
    c = make()
    actions = feed(
        c,
        UserSpeechStarted(0.0),
        UserTranscript(2.0, "dün akşam", True),  # too early and too short on its own
        UserTranscript(4.5, "arkadaşımla buluştum", True),
    )
    assert len(actions) == 1
    assert reasons(c, "backchannel") == ["too_early", "clause_boundary"]


def test_a_closed_sentence_starts_a_fresh_clause():
    c = make(Settings(backchannel_cooldown_s=0))
    feed(c, UserSpeechStarted(0.0), UserTranscript(4.0, "nasıl olacak acaba bu iş?", True))
    actions = feed(c, UserTranscript(8.0, "dün akşam arkadaşımla buluştum", True))
    assert len(actions) == 1  # the earlier question does not poison the next sentence


def test_backchannel_is_withheld_while_the_clips_are_not_ready_and_spends_no_budget():
    c = make(backchannel_audio_ready=False)
    feed(c, UserSpeechStarted(0.0))
    assert feed(c, UserTranscript(4.0, CLAUSE, True)) == []
    assert reasons(c, "backchannel") == ["no_audio"]
    c.backchannel_audio_ready = True
    assert len(feed(c, UserTranscript(5.0, CLAUSE, True))) == 1  # no cooldown was consumed


def test_backchannel_budget_resets_for_the_next_turn():
    cfg = Settings(backchannel_max_per_turn=1, backchannel_cooldown_s=0)
    c = make(cfg)
    first = feed(
        c,
        UserSpeechStarted(0.0),
        UserTranscript(4.0, CLAUSE, True),
        UserTranscript(8.0, CLAUSE, True),  # capped
        UserSpeechEnded(9.0),
        UserTurnCommitted(9.5, CLAUSE),
    )
    assert sum(isinstance(a, Backchannel) for a in first) == 1
    second = feed(c, UserSpeechStarted(20.0), UserTranscript(24.0, CLAUSE, True))
    assert sum(isinstance(a, Backchannel) for a in second) == 1


def test_agent_speaking_state_is_tracked_and_released():
    c = make()
    feed(c, AgentStateChanged(0.0, "speaking"), UserSpeechStarted(1.0))
    assert feed(c, UserTranscript(6.0, CLAUSE, True)) == []
    feed(c, AgentStateChanged(6.5, "listening"))
    assert len(feed(c, UserTranscript(12.0, CLAUSE, True))) == 1


def test_interrupted_text_is_returned_once_then_forgotten():
    c = make()
    spoken = "Randevunuzu perşembe günü saat ikiye aldım ve"
    feed(c, AgentSpeechInterrupted(1.0, spoken))
    first = feed(c, UserTurnCommitted(5.0, "dur bir dakika"))
    notes = [a for a in first if isinstance(a, ContextNote)]
    assert [n.topic for n in notes] == ["resume"]
    assert spoken in notes[0].text
    assert not feed(c, UserTurnCommitted(9.0, "peki tamam"))
    assert reasons(c, "resume") == ["resume", "no_interruption"]


def test_takeover_uses_a_takeover_phrase_and_the_locale_instruction():
    c = make()
    (action,) = feed(c, UserTurnLimitExceeded(30.0, "ve sonra"))
    assert isinstance(action, Takeover)
    assert action.text in TURKISH.markers[MarkerFunction.TAKEOVER]
    assert action.instruction == TURKISH.takeover_instruction


def test_takeover_is_taken_once_per_monologue_and_again_after_the_agent_spoke():
    c = make()
    first = feed(
        c, UserTurnLimitExceeded(30.0), UserTurnLimitExceeded(30.5), UserTurnLimitExceeded(31.0)
    )
    assert len(first) == 1
    assert reasons(c, "takeover") == ["taken", "already_taken", "already_taken"]
    feed(c, AgentStateChanged(32.0, "speaking"), AgentStateChanged(36.0, "listening"))
    assert len(feed(c, UserTurnLimitExceeded(66.0))) == 1


def test_takeover_gate_also_resets_when_the_turn_commits():
    c = make()
    feed(c, UserTurnLimitExceeded(30.0), UserTurnCommitted(32.0, "tamam"))
    assert len(feed(c, UserTurnLimitExceeded(70.0))) == 1


def test_expected_latency_needs_two_samples_and_uses_the_median():
    c = make(Settings(latency_window=3))
    assert c.expected_latency_s() is None
    feed(c, ReplyLatencyMeasured(1.0, 500))
    assert c.expected_latency_s() is None
    feed(c, ReplyLatencyMeasured(2.0, 900), ReplyLatencyMeasured(3.0, 5000))
    assert c.expected_latency_s() == 0.9
    feed(c, ReplyLatencyMeasured(4.0, 600), ReplyLatencyMeasured(5.0, 700))  # window slides
    assert c.expected_latency_s() == 0.7


def test_filler_comes_first_when_replies_are_slow():
    c = make()
    feed(c, ReplyLatencyMeasured(1.0, 2500), ReplyLatencyMeasured(2.0, 2500))
    actions = feed(c, UserTurnCommitted(9.0, "bana yarınki toplantıyı özetler misin"))
    assert isinstance(actions[0], Filler)
    assert actions[0].text in TURKISH.markers[MarkerFunction.THINKING]


FAST_TEXT = "yarın sabah dokuzda ofise gelip raporu teslim etmem lazım ama yolda trafik olabilir"


def test_pace_change_is_announced_with_the_locale_hint_and_only_once():
    c = make()
    first = feed(c, UserSpeechStarted(0.0), UserSpeechEnded(4.0), UserTurnCommitted(4.4, FAST_TEXT))
    (change,) = [a for a in first if isinstance(a, PaceChanged)]
    assert change.pace is Pace.FAST
    assert change.hint == TURKISH.pace_hints[Pace.FAST]
    second = feed(
        c, UserSpeechStarted(10.0), UserSpeechEnded(14.0), UserTurnCommitted(14.4, FAST_TEXT)
    )
    assert not any(isinstance(a, PaceChanged) for a in second)


def test_previewing_a_fast_draft_does_not_change_the_final_slow_turn() -> None:
    c = make()
    feed(c, UserSpeechStarted(0.0))
    assert c.preview_pace_hint(3.0, FAST_TEXT) == TURKISH.pace_hints[Pace.FAST]
    assert not c.trace
    actions = feed(c, UserSpeechEnded(10.0), UserTurnCommitted(10.0, FAST_TEXT))
    assert [a.pace for a in actions if isinstance(a, PaceChanged)] == [Pace.SLOW]
    assert reasons(c, "pace") == ["slow"]


def test_pace_hint_can_be_switched_off():
    c = make(Settings(pace_mirroring_enabled=False))
    actions = feed(
        c, UserSpeechStarted(0.0), UserSpeechEnded(4.0), UserTurnCommitted(4.4, FAST_TEXT)
    )
    assert not any(isinstance(a, PaceChanged) for a in actions)


def test_observer_sees_every_event_with_its_actions():
    seen = []
    c = make(observer=lambda event, actions: seen.append((event, list(actions))))
    feed(c, UserTurnLimitExceeded(30.0))
    assert len(seen) == 1
    assert isinstance(seen[0][1][0], Takeover)


def test_a_failing_observer_never_costs_the_conversation_its_actions(caplog):
    def broken(event, actions):
        raise OSError("disk full")

    c = make(observer=broken)
    actions = feed(c, UserTurnLimitExceeded(30.0))
    assert len(actions) == 1
    assert "session observer failed" in caplog.text


def test_coordinator_is_deterministic():
    def run():
        c = make(locale=ENGLISH)
        return feed(
            c,
            UserSpeechStarted(0.0),
            UserTranscript(4.0, "we drove up to the lake yesterday", True),
            UserTranscript(9.5, "and the weather was surprisingly nice", True),
        )

    assert run() == run()
