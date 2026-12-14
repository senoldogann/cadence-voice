"""The LiveKit adapter, tested with real LiveKit event and message types.

Only the live session is replaced: ``FakeSession`` records the handlers registered with
``@session.on(...)`` so that tests can fire real events at them.
"""

import asyncio
from types import SimpleNamespace

import pytest
from livekit.agents import (
    AgentStateChangedEvent,
    ConversationItemAddedEvent,
    StopResponse,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
    UserTurnExceededEvent,
    llm,
)
from livekit.plugins import silero

from cadence import agent as agent_module
from cadence.agent import (
    CadenceAgent,
    Runtime,
    build_session,
    build_turn_handling,
    wire_session_events,
)
from cadence.backend import BackendError, EchoBackend
from cadence.coordinator import TurnCoordinator
from cadence.events import (
    AgentSpeechInterrupted,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTurnCommitted,
)
from cadence.locales import ENGLISH, TURKISH
from cadence.markers import MarkerFunction, MarkerPicker
from cadence.metrics import LatencyTracker
from cadence.pace import Pace
from cadence.settings import Settings

CLAUSE = "dün akşam arkadaşımla buluşmaya gittim"
SPOKEN = "Randevunuzu perşembe günü saat ikiye aldım ve"


class FakeSession:
    """Collects handlers registered with ``@session.on(...)`` so tests can fire events."""

    def __init__(self) -> None:
        self.handlers: dict[str, object] = {}

    def on(self, name):
        def register(fn):
            self.handlers[name] = fn
            return fn

        return register

    def fire(self, name, event):
        self.handlers[name](event)


class FakePlayer:
    def __init__(self, ready: bool | set[str] = True) -> None:
        self.ready = ready
        self.attempts: list[str] = []
        self.played: list[str] = []
        self.stops = 0

    def play(self, phrase: str) -> bool:
        self.attempts.append(phrase)
        if self.ready is True or (isinstance(self.ready, set) and phrase in self.ready):
            self.played.append(phrase)
            return True
        return False

    def stop(self) -> None:
        self.stops += 1


def make_runtime(backend=None, cfg=None, locale=TURKISH) -> Runtime:
    cfg = cfg or Settings()
    return Runtime(
        cfg=cfg,
        locale=locale,
        coordinator=TurnCoordinator(cfg, locale, MarkerPicker(locale.markers, seed=1)),
        backend=backend or EchoBackend(),
        tracker=LatencyTracker(cfg.latency_budget_ms),
        session_id="room-1",
    )


class RecordingAgent(CadenceAgent):
    """The real agent with its four session seams replaced by recorders."""

    def __init__(self, runtime: Runtime) -> None:
        super().__init__(runtime)
        self.said: list[str] = []
        self.waited_said: list[str] = []
        self.replies: list[str] = []
        self.waited_replies: list[dict[str, str]] = []
        self.instruction_updates: list[str] = []

    def _say(self, text: str) -> None:
        self.said.append(text)

    async def _say_and_wait(self, text: str) -> None:
        self.waited_said.append(text)

    def _reply(self, instructions: str) -> None:
        self.replies.append(instructions)

    async def _reply_and_wait(self, *, transcript: str, instructions: str) -> None:
        self.waited_replies.append({"transcript": transcript, "instructions": instructions})

    async def update_instructions(self, instructions: str) -> None:
        self.instruction_updates.append(instructions)


def exceeded(transcript="ve sonra şöyle bir şey oldu"):
    return UserTurnExceededEvent(
        transcript=transcript,
        accumulated_transcript=transcript,
        accumulated_word_count=6,
        duration=31.0,
    )


# ---------------------------------------------------------------------------- configuration


def test_module_imports_and_exposes_the_worker_server():
    from cadence import agent

    assert agent.server is not None
    assert callable(agent.main)
    assert agent.server.setup_fnc is agent.prewarm


def test_turn_handling_carries_the_configured_values():
    cfg = Settings(endpoint_min_delay_s=0.2, takeover_after_s=20, takeover_after_words=80)
    options = build_turn_handling(cfg, "stt")
    assert options["turn_detection"] == "stt"
    assert options["endpointing"] == {"mode": "dynamic", "min_delay": 0.2, "max_delay": 2.5}
    assert options["user_turn_limit"] == {"max_duration": 20, "max_words": 80}
    assert options["preemptive_generation"] == {"enabled": True, "preemptive_tts": True}
    assert "mode" not in options["interruption"]  # auto: let LiveKit choose the best strategy
    assert options["interruption"]["resume_false_interruption"] is True
    assert options["interruption"]["min_words"] == 1


def test_interruption_mode_is_passed_through_when_pinned():
    options = build_turn_handling(Settings(interruption_mode="adaptive"), "stt")
    assert options["interruption"]["mode"] == "adaptive"


@pytest.mark.parametrize("locale", [TURKISH, ENGLISH], ids=lambda loc: loc.code)
def test_the_agent_registers_the_bot_tool_with_the_locale_description(locale):
    agent = CadenceAgent(make_runtime(locale=locale))
    (tool,) = agent.tools
    assert tool.id == "ask_bot"
    assert tool.info.description == locale.bot_tool_description
    assert agent.instructions == locale.persona


@pytest.mark.parametrize(
    ("locale", "timestamps"),
    [(TURKISH, False), (ENGLISH, True)],
    ids=lambda x: getattr(x, "code", x),
)
async def test_build_session_only_asks_for_word_timestamps_where_cartesia_has_them(
    monkeypatch, locale, timestamps
):
    for key in ("CARTESIA_API_KEY", "DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "test-key")
    cfg = Settings(language=locale.code, tts="cartesia:sonic-3")
    session, pipeline = build_session(cfg, locale, silero.VAD.load())
    assert pipeline.tts.capabilities.aligned_transcript is timestamps
    assert session is not None


# ---------------------------------------------------------------------------- agent hooks


async def test_greeting_uses_the_locale_instruction():
    agent = RecordingAgent(make_runtime())
    await agent.on_enter()
    assert agent.replies == [TURKISH.greeting_instruction]


def user_message(text):
    return SimpleNamespace(text_content=text)


def turn_context():
    added = []
    return SimpleNamespace(add_message=lambda **kw: added.append(kw)), added


async def test_side_talk_stops_livekit_before_reply_scheduling() -> None:
    agent = RecordingAgent(make_runtime())
    ctx, added = turn_context()
    with pytest.raises(StopResponse):
        await agent.on_user_turn_completed(ctx, user_message("Zeynep, suyu bana uzatır mısın?"))
    with pytest.raises(StopResponse):
        await agent.on_user_turn_completed(ctx, user_message("Evet, onu da."))
    assert not agent.said
    assert not added
    await agent.on_user_turn_completed(ctx, user_message("Dot, saat kaç?"))
    await agent.on_user_turn_completed(ctx, user_message("Evet, onu da."))


async def test_turn_completion_speaks_the_filler_and_injects_the_resume_note():
    rt = make_runtime()
    rt.coordinator.handle(ReplyLatencyMeasured(0.0, 2500))
    rt.coordinator.handle(ReplyLatencyMeasured(0.0, 2500))
    rt.coordinator.handle(AgentSpeechInterrupted(0.0, SPOKEN))
    agent = RecordingAgent(rt)
    ctx, added = turn_context()

    await agent.on_user_turn_completed(ctx, user_message("bana yarınki toplantıyı özetler misin"))

    assert agent.said[0] in TURKISH.markers[MarkerFunction.THINKING]
    assert rt.filler_pending is True
    assert [m["role"] for m in added] == ["system"]
    assert "Randevunuzu perşembe" in added[0]["content"]


async def test_a_failing_action_costs_only_that_action(caplog):
    rt = make_runtime()
    rt.coordinator.handle(ReplyLatencyMeasured(0.0, 2500))
    rt.coordinator.handle(ReplyLatencyMeasured(0.0, 2500))
    rt.coordinator.handle(AgentSpeechInterrupted(0.0, SPOKEN))

    class SayFails(RecordingAgent):
        def _say(self, text: str) -> None:
            raise RuntimeError("session is closing")

    agent = SayFails(rt)
    ctx, added = turn_context()
    await agent.on_user_turn_completed(ctx, user_message("bana yarınki toplantıyı özetler misin"))

    assert "could not carry out filler" in caplog.text
    assert rt.filler_pending is False  # the flag is set only after the filler was really spoken
    assert [m["role"] for m in added] == ["system"]  # the resume note was still delivered


async def test_pace_change_updates_the_standing_instructions_not_the_turn_context():
    rt = make_runtime()
    agent = RecordingAgent(rt)
    ctx, added = turn_context()
    text = "yarın sabah dokuzda ofise gelip raporu teslim etmem lazım ama yolda trafik olabilir"
    rt.coordinator.handle(UserSpeechStarted(0.0))
    rt.coordinator.handle(UserSpeechEnded(4.0))
    await agent.on_user_turn_completed(ctx, user_message(text))

    assert added == []  # nothing in the context: preemptive generation stays valid
    assert agent.instruction_updates == [f"{TURKISH.persona}\n\n{TURKISH.pace_hints[Pace.FAST]}"]


async def test_returning_to_a_normal_pace_restores_the_plain_persona():
    agent = RecordingAgent(make_runtime())
    await agent._follow_pace("")
    assert agent.instruction_updates == [TURKISH.persona]


async def test_a_failure_in_the_decisions_never_blocks_the_reply(caplog):
    rt = make_runtime()

    def explode(event):
        raise RuntimeError("bug in the core")

    rt.coordinator.handle = explode
    agent = RecordingAgent(rt)
    ctx, added = turn_context()
    await agent.on_user_turn_completed(
        ctx, user_message("merhaba nasılsın bugün")
    )  # must not raise
    assert "turn-taking decisions failed" in caplog.text
    assert added == []


async def test_exceeding_the_turn_limit_hands_the_transcript_to_the_model_without_tools():
    agent = RecordingAgent(make_runtime())
    await agent.on_user_turn_exceeded(exceeded("ve sonra şöyle bir şey oldu"))
    assert agent.waited_said[0] in TURKISH.markers[MarkerFunction.TAKEOVER]
    assert agent.waited_replies == [
        {
            "transcript": "ve sonra şöyle bir şey oldu",
            "instructions": TURKISH.takeover_instruction,
        }
    ]


async def test_the_floor_is_taken_once_even_if_the_limit_event_repeats():
    agent = RecordingAgent(make_runtime())
    for _ in range(3):
        await agent.on_user_turn_exceeded(exceeded())
    assert len(agent.waited_replies) == 1


async def test_bot_tool_returns_the_backend_reply():
    agent = RecordingAgent(make_runtime())
    assert "toplantı" in await agent._ask_bot("toplantı ne zaman")


async def test_bot_tool_says_a_filler_only_when_the_backend_is_slow():
    class Slow:
        async def ask(self, request, *, session_id):
            await asyncio.sleep(0.1)
            return "tamam"

    rt = make_runtime(Slow(), Settings(tool_slow_after_s=0.01))
    agent = RecordingAgent(rt)
    assert await agent._ask_bot("x") == "tamam"
    assert len(agent.said) == 1
    assert rt.filler_pending is True


@pytest.mark.parametrize("locale", [TURKISH, ENGLISH], ids=lambda loc: loc.code)
async def test_bot_tool_degrades_gracefully_in_the_users_language(locale):
    class Broken:
        async def ask(self, request, *, session_id):
            raise BackendError("down")

    agent = RecordingAgent(make_runtime(Broken(), locale=locale))
    assert await agent._ask_bot("x") == locale.bot_unavailable_instruction


# ---------------------------------------------------------------------------- event wiring


@pytest.fixture
def wired():
    session = FakeSession()
    rt = make_runtime()
    rt.backchannels = FakePlayer()
    wire_session_events(session, rt)
    return session, rt


def user_state(old, new, t):
    return UserStateChangedEvent(old_state=old, new_state=new, created_at=t)


def transcript(text, t, final=True):
    return UserInputTranscribedEvent(transcript=text, is_final=final, created_at=t)


def assistant(text="tamam", *, interrupted=False, metrics=None):
    message = llm.ChatMessage(
        role="assistant", content=[text], interrupted=interrupted, metrics=metrics or {}
    )
    return ConversationItemAddedEvent(item=message)


def test_clause_boundary_while_the_user_speaks_plays_a_backchannel(wired):
    session, rt = wired
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0))
    assert len(rt.backchannels.played) == 1


def test_final_transcript_after_the_user_went_quiet_plays_nothing(wired):
    session, rt = wired
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_state_changed", user_state("speaking", "listening", 4.8))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0))
    assert rt.backchannels.played == []


def test_partial_transcripts_play_nothing(wired):
    session, rt = wired
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0, final=False))
    assert rt.backchannels.played == []


def test_a_missing_clip_does_not_silence_the_whole_kind_of_backchannel():
    session = FakeSession()
    rt = make_runtime()
    rt.backchannels = FakePlayer(ready={"tabii", "anladım"})  # only some clips rendered
    wire_session_events(session, rt)
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0))
    assert len(rt.backchannels.played) == 1
    assert rt.backchannels.played[0] in {"tabii", "anladım"}


def test_when_no_clip_exists_the_backchannel_is_given_up_quietly(caplog):
    session = FakeSession()
    rt = make_runtime()
    rt.backchannels = FakePlayer(ready=False)
    wire_session_events(session, rt)
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0))
    assert rt.backchannels.played == []
    assert len(rt.backchannels.attempts) == 4
    assert "no rendered clip" in caplog.text


def test_a_backchannel_is_cut_when_the_agent_starts_to_speak(wired):
    session, rt = wired
    session.fire(
        "agent_state_changed",
        AgentStateChangedEvent(old_state="thinking", new_state="speaking", created_at=1.0),
    )
    assert rt.backchannels.stops == 1


def test_without_a_player_the_core_is_simply_not_ready_and_nothing_crashes():
    session = FakeSession()
    rt = make_runtime()  # no player attached
    wire_session_events(session, rt)
    session.fire("user_state_changed", user_state("listening", "speaking", 0.0))
    session.fire("user_input_transcribed", transcript(CLAUSE, 5.0))


def test_interrupted_assistant_message_reaches_the_coordinator(wired):
    session, rt = wired
    session.fire("conversation_item_added", assistant(SPOKEN, interrupted=True))
    notes = rt.coordinator.handle(UserTurnCommitted(9.0, "devam et"))
    assert [n.topic for n in notes] == ["resume"]


# The assistant message of a real call carries these keys; end_of_turn_delay is on the user's.
REPORT = {"e2e_latency": 1.4, "llm_node_ttft": 0.2, "tts_node_ttfb": 0.1}


def user_turn(end_of_turn_delay=0.3):
    message = llm.ChatMessage(
        role="user", content=["merhaba"], metrics={"end_of_turn_delay": end_of_turn_delay}
    )
    return ConversationItemAddedEvent(item=message)


def test_the_filler_policy_is_fed_the_pipeline_latency_not_the_end_to_end_one(wired):
    session, rt = wired
    for _ in range(2):
        session.fire("conversation_item_added", user_turn(0.3))
        session.fire("conversation_item_added", assistant(metrics=REPORT))
    assert len(rt.tracker.samples) == 2
    first = rt.tracker.samples[0]
    assert first.e2e_ms == pytest.approx(1400)
    assert first.end_of_turn_ms == pytest.approx(300)  # taken from the user's message
    assert rt.coordinator.expected_latency_s() == pytest.approx(0.6)  # 0.3 + 0.2 + 0.1


def test_without_a_user_report_the_assistant_parts_still_give_a_pipeline_latency(wired):
    session, rt = wired
    for _ in range(2):
        session.fire("conversation_item_added", assistant(metrics=REPORT))
    assert rt.coordinator.expected_latency_s() == pytest.approx(0.3)


def test_a_filler_turn_without_parts_is_logged_but_never_teaches_the_policy(wired):
    session, rt = wired
    for _ in range(2):
        rt.filler_pending = True
        session.fire("conversation_item_added", assistant(metrics={"e2e_latency": 2.0}))
    assert [s.after_filler for s in rt.tracker.samples] == [True, True]
    assert rt.coordinator.expected_latency_s() is None  # nothing trustworthy to learn from
    assert rt.filler_pending is False


SLOW_TURN = {"e2e_latency": 2.2, "llm_node_ttft": 1.6, "tts_node_ttfb": 0.2}
FILLER_TURN = {
    "e2e_latency": 2.4,
    "llm_node_ttft": 0.2,
    "tts_node_ttfb": 0.1,
}  # filler played first
REQUEST = "bana yarınki toplantıyı özetler misin"


async def test_the_filler_switches_itself_off_once_the_pipeline_is_fast_again(wired):
    """The lock-out found in review: with real-shaped reports a filler must not keep itself on."""
    session, rt = wired
    agent = RecordingAgent(rt)

    for _ in range(2):  # two slow replies, no filler yet
        session.fire("conversation_item_added", user_turn(0.3))
        session.fire("conversation_item_added", assistant(metrics=SLOW_TURN))
    ctx, _ = turn_context()
    await agent.on_user_turn_completed(ctx, user_message(REQUEST))
    assert len(agent.said) == 1  # the pipeline is slow, so a filler is right

    for _ in range(4):  # the pipeline is fast again, but every reply now follows a filler
        rt.filler_pending = True
        session.fire("conversation_item_added", user_turn(0.3))
        session.fire("conversation_item_added", assistant(metrics=FILLER_TURN))
    assert rt.coordinator.expected_latency_s() == pytest.approx(0.6)  # window median, not 2.4

    await agent.on_user_turn_completed(ctx, user_message(REQUEST))
    assert len(agent.said) == 1  # no second filler: it switched itself off


def test_the_filler_flag_is_consumed_by_the_next_reply_only(wired):
    session, rt = wired
    rt.filler_pending = True
    session.fire("conversation_item_added", assistant(metrics=REPORT))
    session.fire("conversation_item_added", assistant(metrics=REPORT))
    assert [s.after_filler for s in rt.tracker.samples] == [True, False]


def test_user_messages_never_reach_the_latency_log(wired):
    session, rt = wired
    session.fire("conversation_item_added", user_turn(0.3))
    assert rt.tracker.samples == []


def test_user_messages_and_handoffs_are_ignored(wired):
    session, rt = wired
    session.fire(
        "conversation_item_added",
        ConversationItemAddedEvent(item=llm.ChatMessage(role="user", content=["selam"])),
    )
    session.fire(
        "conversation_item_added",
        ConversationItemAddedEvent(item=llm.AgentHandoff(new_agent_id="other-agent")),
    )
    assert rt.tracker.samples == []


def test_an_unwritable_latency_log_does_not_break_the_call(wired, tmp_path):
    session, rt = wired
    blocker = tmp_path / "file"
    blocker.write_text("x")
    rt.tracker = LatencyTracker(path=blocker / "latency.jsonl")  # parent is a file: OSError
    session.fire("conversation_item_added", assistant(metrics=REPORT))
    assert rt.coordinator.expected_latency_s() is None  # one sample only, and no exception


# ---------------------------------------------------------------------------- prewarm


def test_prewarm_loads_the_vad_and_the_plugins_of_the_configured_chains(monkeypatch):
    preloaded = []
    loaded_with = []
    monkeypatch.setattr(
        agent_module.silero.VAD, "load", lambda **options: loaded_with.append(options) or "the-vad"
    )
    monkeypatch.setattr(agent_module, "preload_plugins", lambda cfg: preloaded.append(cfg))
    monkeypatch.setenv("CADENCE_VAD_MIN_SILENCE_S", "0.4")
    process = SimpleNamespace(userdata={})
    agent_module.prewarm(process)
    assert process.userdata["vad"] == "the-vad"
    assert loaded_with == [{"min_silence_duration": 0.4}]  # the setting reaches the detector
    assert len(preloaded) == 1


def test_prewarm_survives_an_invalid_configuration_and_logs_it(monkeypatch, caplog):
    monkeypatch.setattr(agent_module.silero.VAD, "load", lambda **options: "the-vad")
    monkeypatch.setenv("CADENCE_PROFILE", "mainframe")
    process = SimpleNamespace(userdata={})
    with caplog.at_level("ERROR", logger="cadence"):
        agent_module.prewarm(process)
    assert process.userdata["vad"] == "the-vad"
    assert "invalid configuration" in caplog.text


# ---------------------------------------------------------------------------- openers


async def test_the_opener_is_played_from_memory_and_the_reply_is_not_queued_behind_it():
    rt = make_runtime()
    rt.openers = FakePlayer()
    agent = RecordingAgent(rt)
    ctx, _ = turn_context()

    await agent.on_user_turn_completed(ctx, user_message("bana yarınki toplantıyı özetler misin"))

    assert len(rt.openers.played) == 1
    assert rt.openers.played[0] in TURKISH.markers[MarkerFunction.OPENER]
    assert agent.said == []  # nothing is said through the session: no queue in front of the reply
    assert rt.filler_pending is False  # the answer's latency is not inflated by an opener


async def test_an_opener_whose_clip_is_missing_is_swapped_for_another_phrase():
    rt = make_runtime()
    first = TURKISH.markers[MarkerFunction.OPENER]
    rt.openers = FakePlayer(ready=set(first[1:]))  # the first phrase never rendered
    agent = RecordingAgent(rt)
    ctx, _ = turn_context()

    await agent.on_user_turn_completed(ctx, user_message("bana yarınki toplantıyı özetler misin"))

    assert len(rt.openers.played) <= 1  # one opener at most, never a burst
    assert all(phrase in first for phrase in rt.openers.attempts)


async def test_without_an_opener_player_the_turn_still_completes():
    rt = make_runtime()  # rt.openers is None: clips are still rendering
    agent = RecordingAgent(rt)
    ctx, added = turn_context()
    await agent.on_user_turn_completed(ctx, user_message("bana yarınki toplantıyı özetler misin"))
    assert added == []
    assert agent.said == []


def test_agent_speech_stops_a_backchannel_but_never_cuts_an_opener_off():
    rt = make_runtime()
    rt.backchannels = FakePlayer()
    rt.openers = FakePlayer()
    session = FakeSession()
    wire_session_events(session, rt)
    session.fire("agent_state_changed", SimpleNamespace(created_at=1.0, new_state="speaking"))
    assert rt.backchannels.stops == 1
    assert rt.openers.stops == 0
