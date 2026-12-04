"""The agent running inside a real ``AgentSession`` (text mode, scripted LLM, no keys needed).

This is the check that the adapter really fits LiveKit Agents: greeting, tool schema, tool
execution through ``CadenceAgent`` and the turn-handling options being accepted by the session.
"""

import pytest
from livekit.agents import AgentSession, UserTurnExceededEvent, inference, llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN

from cadence.agent import CadenceAgent, Runtime, build_turn_handling
from cadence.backend import EchoBackend
from cadence.coordinator import TurnCoordinator
from cadence.locales import ENGLISH
from cadence.markers import MarkerFunction
from cadence.metrics import LatencyTracker
from cadence.pace import Pace
from cadence.settings import Settings


class _ScriptedStream(llm.LLMStream):
    def __init__(self, owner, *, chat_ctx, tools, conn_options, step):
        super().__init__(owner, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._step = step

    async def _run(self):
        if self._step == 1:  # first user turn: call the bot tool
            call = llm.FunctionToolCall(
                name="ask_bot", arguments='{"request": "meeting time"}', call_id="call-1"
            )
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[call])
        else:
            delta = llm.ChoiceDelta(role="assistant", content=f"scripted reply {self._step}")
        self._event_ch.send_nowait(llm.ChatChunk(id=f"chunk-{self._step}", delta=delta))


class ScriptedLLM(llm.LLM):
    def __init__(self):
        super().__init__()
        self.instructions_seen: list[str] = []
        self.tool_choices: list[object] = []
        self.calls = 0

    def chat(
        self,
        *,
        chat_ctx,
        tools=None,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls=NOT_GIVEN,
        tool_choice=NOT_GIVEN,
        extra_kwargs=NOT_GIVEN,
    ):
        step = self.calls
        self.calls += 1
        self.instructions_seen.append(str(chat_ctx.to_dict()))
        self.tool_choices.append(tool_choice)
        return _ScriptedStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options, step=step
        )


def make_runtime() -> Runtime:
    cfg = Settings(language="en")
    return Runtime(
        cfg=cfg,
        locale=ENGLISH,
        coordinator=TurnCoordinator(cfg, ENGLISH),
        backend=EchoBackend(),
        tracker=LatencyTracker(),
        session_id="room-42",
    )


async def test_greeting_then_a_tool_call_runs_through_the_real_session():
    fake = ScriptedLLM()
    async with AgentSession(llm=fake) as session:
        await session.start(CadenceAgent(make_runtime()))
        result = await session.run(user_input="when is my meeting")

    kinds = [type(event).__name__ for event in result.events]
    assert kinds == ["FunctionCallEvent", "FunctionCallOutputEvent", "ChatMessageEvent"]
    output = result.events[1].item
    assert output.name == "ask_bot"
    assert "meeting time" in output.output
    assert not output.is_error
    assert fake.calls == 3  # greeting, tool request, reply that uses the tool result


async def test_the_locale_greeting_instruction_reaches_the_model():
    fake = ScriptedLLM()
    async with AgentSession(llm=fake) as session:
        await session.start(CadenceAgent(make_runtime()))
    assert ENGLISH.greeting_instruction in fake.instructions_seen[0]


class _TextOnlyAgent(CadenceAgent):
    """Real agent; only the spoken filler is skipped because text mode has no TTS."""

    async def _say_and_wait(self, text: str) -> None:
        self.spoken = text


async def test_the_takeover_reply_sees_the_monologue_and_cannot_call_tools():
    fake = ScriptedLLM()
    async with AgentSession(llm=fake) as session:
        agent = _TextOnlyAgent(make_runtime())
        await session.start(agent)
        calls_before = fake.calls
        event = UserTurnExceededEvent(
            transcript="ZZZ-MONOLOGUE-MARKER and then something else happened",
            accumulated_transcript="ZZZ-MONOLOGUE-MARKER and then something else happened",
            accumulated_word_count=8,
            duration=31.0,
        )
        await agent.on_user_turn_exceeded(event)

    assert fake.calls == calls_before + 1
    context_seen_by_the_model = fake.instructions_seen[-1]
    assert "ZZZ-MONOLOGUE-MARKER" in context_seen_by_the_model  # the user's words, not a bare order
    assert ENGLISH.takeover_instruction in context_seen_by_the_model
    assert fake.tool_choices[-1] == "none"
    assert agent.spoken in ENGLISH.markers[MarkerFunction.TAKEOVER]


async def test_following_a_pace_changes_the_standing_instructions_of_the_live_agent():
    async with AgentSession(llm=ScriptedLLM()) as session:
        agent = CadenceAgent(make_runtime())
        await session.start(agent)
        await agent._follow_pace(ENGLISH.pace_hints[Pace.FAST])
        assert agent.instructions == f"{ENGLISH.persona}\n\n{ENGLISH.pace_hints[Pace.FAST]}"
        await agent._follow_pace("")
        assert agent.instructions == ENGLISH.persona


@pytest.mark.parametrize("mode", ["auto", "vad", "adaptive"])
async def test_the_session_accepts_our_turn_handling_options(mode):
    options = build_turn_handling(
        Settings(interruption_mode=mode), inference.TurnDetector(version="v1-mini")
    )
    session = AgentSession(llm=ScriptedLLM(), turn_handling=options)
    assert session is not None
