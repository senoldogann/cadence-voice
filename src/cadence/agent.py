"""LiveKit Agents adapter: the thin layer that connects the conversation core to a real call.

Everything with judgment in it lives in ``cadence.coordinator`` and ``cadence.policy``. This
module only (1) translates LiveKit events into core events, (2) carries out the core's actions,
and (3) builds the session. If you keep it thin, swapping LiveKit for another runtime later
means rewriting this one file.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    AgentStateChangedEvent,
    AudioConfig,
    BackgroundAudioPlayer,
    ChatContext,
    ChatMessage,
    ConversationItemAddedEvent,
    JobContext,
    JobProcess,
    StopResponse,
    TurnHandlingOptions,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
    UserTurnExceededEvent,
    cli,
    function_tool,
    inference,
)
from livekit.plugins import silero

from .actions import Backchannel, ContextNote, Filler, Opener, PaceChanged, Takeover
from .backchannel_audio import BackchannelPlayer, ClipLibrary, synthesize_to_frames
from .backend import BackendError, BotBackend, ask_with_slow_callback, backend_from_env
from .coordinator import TurnCoordinator
from .events import (
    AgentSpeechInterrupted,
    AgentStateChanged,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTranscript,
    UserTurnCommitted,
    UserTurnLimitExceeded,
)
from .locales import Locale, get_locale
from .markers import PRERENDERED_FUNCTIONS, MarkerFunction
from .metrics import LatencyTracker, TurnLatency
from .providers.build import Pipeline, build_pipeline, preload_plugins
from .recorder import SessionRecorder
from .settings import Settings

load_dotenv(".env")  # job processes are spawned fresh and need the variables at import time
log = logging.getLogger("cadence")

#: Rendered backchannel audio, shared by every session in this worker process.
_CLIP_CACHE: dict[str, list[Any]] = {}

#: How many phrases of a function are tried before a backchannel is given up.
_BACKCHANNEL_PICK_ATTEMPTS = 4


@dataclass
class Runtime:
    """Everything one call needs, bundled so that the pieces stay decoupled."""

    cfg: Settings
    locale: Locale
    coordinator: TurnCoordinator
    backend: BotBackend
    tracker: LatencyTracker
    session_id: str = ""
    backchannels: BackchannelPlayer[Any] | None = None
    #: Plays openers from the same clips on its own handle, so that the agent starting to speak
    #: (which stops a backchannel) does not cut a "hmm" off in the middle.
    openers: BackchannelPlayer[Any] | None = None
    mixer: BackgroundAudioPlayer | None = None
    #: A filler was spoken for the reply that is being prepared; its latency is then inflated.
    filler_pending: bool = False
    #: LiveKit reports the end-of-turn delay on the *user's* message; it is paired with the
    #: assistant message that answers it.
    last_end_of_turn_s: float | None = None
    background_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


class CadenceAgent(Agent):
    def __init__(self, runtime: Runtime) -> None:
        # The tool is built here, not decorated, so that its model-facing description can come
        # from the locale like every other string the model sees.
        ask_bot = function_tool(
            self._ask_bot, name="ask_bot", description=runtime.locale.bot_tool_description
        )
        super().__init__(instructions=runtime.locale.persona, tools=[ask_bot])
        self._rt = runtime

    # The seams below are the only places that touch the live session, which keeps the rest of
    # the class testable without a running call.

    def _say(self, text: str) -> None:
        self.session.say(text, add_to_chat_ctx=False)

    def _reply(self, instructions: str) -> None:
        self.session.generate_reply(instructions=instructions)

    async def _say_and_wait(self, text: str) -> None:
        await self.session.say(text, add_to_chat_ctx=False, allow_interruptions=False)

    async def _reply_and_wait(self, *, transcript: str, instructions: str) -> None:
        await self.session.generate_reply(
            user_input=transcript,
            instructions=instructions,
            allow_interruptions=False,
            tool_choice="none",
        )

    async def on_enter(self) -> None:
        self._reply(self._rt.locale.greeting_instruction)

    async def on_user_turn_completed(self, turn_ctx: ChatContext, new_message: ChatMessage) -> None:
        """Suppress side talk before LiveKit schedules an answer. For ordinary turns a
        failed marker must never prevent the reply."""
        rt = self._rt
        text = new_message.text_content or ""
        try:
            now = time.time()
            quiet = rt.coordinator.stay_silent(now, text)
            actions = rt.coordinator.handle(UserTurnCommitted(t=now, text=text))
        except Exception:
            log.exception("turn-taking decisions failed; replying without them")
            return
        if quiet:
            raise StopResponse()
        for action in actions:
            try:
                match action:
                    case Filler(text=text):
                        self._say(text)
                        rt.filler_pending = True  # only once the filler is really on its way
                    case Opener():
                        _play_ready_opener(rt, action)
                    case ContextNote(text=text):
                        turn_ctx.add_message(role="system", content=text)
                    case PaceChanged(hint=hint):
                        await self._follow_pace(hint)
            except Exception:
                log.exception("could not carry out %s; replying without it", action.kind)

    async def _follow_pace(self, hint: str) -> None:
        """Pace is a standing style, not a per-turn note: changing the instructions only when
        the class changes keeps preemptive generation valid on every other turn."""
        persona = self._rt.locale.persona
        await self.update_instructions(f"{persona}\n\n{hint}" if hint else persona)

    async def on_user_turn_exceeded(self, ev: UserTurnExceededEvent) -> None:
        """Take the floor politely, once per monologue.

        Mirrors LiveKit's default hook: the model gets the transcript of the current turn (it is
        not in the chat context yet), the user cannot cut the answer short, and no tool runs.
        """
        try:
            actions = self._rt.coordinator.handle(
                UserTurnLimitExceeded(t=time.time(), transcript=ev.transcript)
            )
        except Exception:
            log.exception("turn-limit decision failed")
            return
        for action in actions:
            if isinstance(action, Takeover):
                await self._say_and_wait(action.text)
                await self._reply_and_wait(
                    transcript=ev.transcript, instructions=action.instruction
                )

    async def _ask_bot(self, request: str) -> str:
        rt = self._rt

        def say_thinking() -> None:
            self._say(rt.coordinator.picker.pick(MarkerFunction.THINKING))
            rt.filler_pending = True

        try:
            return await ask_with_slow_callback(
                rt.backend,
                request,
                session_id=rt.session_id,
                slow_after_s=rt.cfg.tool_slow_after_s,
                on_slow=say_thinking,
            )
        except BackendError:
            log.warning("bot backend failed; telling the model it is unavailable")
            return rt.locale.bot_unavailable_instruction


def build_turn_handling(cfg: Settings, turn_detection: Any) -> TurnHandlingOptions:
    """Turn-taking configuration for ``AgentSession`` (kept separate so it can be tested)."""
    interruption: dict[str, Any] = {
        "min_duration": cfg.interrupt_min_duration_s,
        "min_words": cfg.interrupt_min_words,
        "resume_false_interruption": True,
    }
    if cfg.interruption_mode != "auto":
        interruption["mode"] = cfg.interruption_mode
    return TurnHandlingOptions(
        turn_detection=turn_detection,
        endpointing={
            "mode": cfg.endpoint_mode,
            "min_delay": cfg.endpoint_min_delay_s,
            "max_delay": cfg.endpoint_max_delay_s,
        },
        interruption=interruption,  # type: ignore[typeddict-item]
        # Start the LLM and TTS while the user is still finishing: first audio arrives earlier.
        preemptive_generation={"enabled": True, "preemptive_tts": True},
        user_turn_limit={
            "max_duration": cfg.takeover_after_s,
            "max_words": cfg.takeover_after_words,
        },
    )


def build_session(
    cfg: Settings, locale: Locale, vad: Any, env: Mapping[str, str] | None = None
) -> tuple[AgentSession[Any], Pipeline]:
    """The speech pipeline for one call. Returns the session and the providers behind it (the
    backchannel clips are rendered through the same TTS)."""
    pipeline = build_pipeline(cfg, locale, vad, env)
    session: AgentSession[Any] = AgentSession(
        vad=vad,
        stt=pipeline.stt,
        llm=pipeline.llm,
        tts=pipeline.tts,
        aec_warmup_duration=cfg.aec_warmup_s,
        turn_handling=build_turn_handling(
            cfg, inference.TurnDetector(version=cfg.turn_detector_version)
        ),
    )
    return session, pipeline


def wire_session_events(session: AgentSession[Any], rt: Runtime) -> None:
    """Translate LiveKit session events into core events and carry out the results."""
    coordinator = rt.coordinator

    @session.on("user_state_changed")
    def _on_user_state(ev: UserStateChangedEvent) -> None:
        if ev.new_state == "speaking":
            coordinator.handle(UserSpeechStarted(t=ev.created_at))
        elif ev.old_state == "speaking":
            coordinator.handle(UserSpeechEnded(t=ev.created_at))

    @session.on("agent_state_changed")
    def _on_agent_state(ev: AgentStateChangedEvent) -> None:
        coordinator.handle(AgentStateChanged(t=ev.created_at, state=ev.new_state))
        if ev.new_state == "speaking" and rt.backchannels is not None:
            rt.backchannels.stop()  # the real reply has begun; any "mm-hmm" must yield

    @session.on("user_input_transcribed")
    def _on_transcript(ev: UserInputTranscribedEvent) -> None:
        # The raw STT flag goes in; the core decides whether this is a moment to react.
        actions = coordinator.handle(
            UserTranscript(t=ev.created_at, text=ev.transcript, final=ev.is_final)
        )
        for action in actions:
            if isinstance(action, Backchannel) and rt.backchannels is not None:
                _play_ready_backchannel(rt, action)

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if not isinstance(item, ChatMessage):
            return
        if item.role == "user":
            delay = (item.metrics or {}).get("end_of_turn_delay")
            rt.last_end_of_turn_s = None if delay is None else float(delay)
            return
        if item.role != "assistant":
            return
        now = time.time()
        after_filler, rt.filler_pending = rt.filler_pending, False
        end_of_turn_s, rt.last_end_of_turn_s = rt.last_end_of_turn_s, None
        if item.interrupted:
            coordinator.handle(AgentSpeechInterrupted(t=now, spoken_text=item.text_content or ""))
            return
        report = dict(item.metrics or {})
        if end_of_turn_s is not None:
            report.setdefault("end_of_turn_delay", end_of_turn_s)
        latency = TurnLatency.from_report(report, after_filler=after_filler)
        if latency is None:
            return
        # Feed the filler policy a latency that the filler itself cannot have inflated.
        for_policy = latency.for_filler_decision_ms()
        if for_policy is not None:
            coordinator.handle(ReplyLatencyMeasured(t=now, latency_ms=for_policy))
        try:
            rt.tracker.record(latency, at=now)
        except OSError:
            log.exception("could not write the latency log")
        log.info(
            "first-audio latency %.0f ms (budget %.0f)%s",
            latency.e2e_ms,
            rt.cfg.latency_budget_ms,
            " after a filler" if after_filler else "",
        )


def _play_ready_backchannel(rt: Runtime, action: Backchannel) -> None:
    """Play the decided phrase; if its clip failed to render, try other phrases of the same
    function, so that one missing clip does not silence a whole kind of backchannel."""
    assert rt.backchannels is not None
    text = action.text
    for _ in range(_BACKCHANNEL_PICK_ATTEMPTS):
        if rt.backchannels.play(text):
            return
        text = rt.coordinator.picker.pick(action.function)
    log.warning("no rendered clip for a %s backchannel; staying silent", action.function.value)


def _play_ready_opener(rt: Runtime, action: Opener) -> None:
    """Play the decided opener from memory; a phrase without a clip is swapped for another."""
    if rt.openers is None:
        return
    text = action.text
    for _ in range(_BACKCHANNEL_PICK_ATTEMPTS):
        if rt.openers.play(text):
            log.info("opener played: %r", text)
            return
        text = rt.coordinator.picker.pick(action.function)
    log.warning("no rendered clip for an opener; staying silent")


async def start_backchannels(
    ctx: JobContext, session: AgentSession[Any], rt: Runtime, pipeline: Pipeline
) -> None:
    """Publish the background-audio track and render the backchannel clips in the background."""
    cfg, locale = rt.cfg, rt.locale
    mixer = BackgroundAudioPlayer()
    await mixer.start(room=ctx.room, agent_session=session)
    rt.mixer = mixer
    library: ClipLibrary[Any] = ClipLibrary(
        lambda text: synthesize_to_frames(pipeline.tts, text),
        cache=_CLIP_CACHE,
        key_prefix=pipeline.voice_key(cfg.tts_voice or cfg.local_tts_voice, locale.code),
    )
    rt.backchannels = BackchannelPlayer(
        library,
        mixer,
        to_audio=lambda source: AudioConfig(source, volume=cfg.backchannel_volume),
    )
    rt.openers = BackchannelPlayer(
        library,
        mixer,
        to_audio=lambda source: AudioConfig(source, volume=cfg.opener_volume),
    )
    phrases = [p for f in PRERENDERED_FUNCTIONS for p in locale.markers[f]]

    async def render() -> None:
        await library.prepare(phrases)
        ready = sum(library.get(p) is not None for p in phrases)
        if ready == 0:
            log.warning("no backchannel clip could be rendered; backchannels stay off")
            return
        log.info("backchannel clips ready: %d of %d", ready, len(phrases))
        rt.coordinator.backchannel_audio_ready = True

    task = asyncio.create_task(render(), name="cadence-render-backchannels")
    rt.background_tasks.add(task)
    task.add_done_callback(rt.background_tasks.discard)


#: ``prewarm`` imports the provider plugins (seconds on a busy machine); LiveKit's 10 s default
#: would declare such a process dead before it is ready.
_PREWARM_TIMEOUT_S = 60.0

server = AgentServer(initialize_process_timeout=_PREWARM_TIMEOUT_S)


def prewarm(proc: JobProcess) -> None:
    """Everything slow happens here, once per worker process, before a call is assigned."""
    try:
        cfg = Settings.from_env()
    except ValueError:
        log.exception("invalid configuration; calls will fail until it is fixed")
        proc.userdata["vad"] = silero.VAD.load()
        return
    proc.userdata["vad"] = silero.VAD.load(min_silence_duration=cfg.vad_min_silence_s)
    preload_plugins(cfg)


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    cfg = Settings.from_env()
    locale = get_locale(cfg.language)
    recorder = SessionRecorder(cfg.record_events_path) if cfg.record_events_path else None
    backend = backend_from_env(os.environ)
    rt = Runtime(
        cfg=cfg,
        locale=locale,
        coordinator=TurnCoordinator(cfg, locale, observer=recorder, backchannel_audio_ready=False),
        backend=backend,
        tracker=LatencyTracker(cfg.latency_budget_ms, cfg.metrics_path),
        session_id=ctx.room.name,
    )
    session, pipeline = build_session(cfg, locale, ctx.proc.userdata["vad"])
    wire_session_events(session, rt)

    @ctx.add_shutdown_callback
    async def _cleanup() -> None:
        log.info("latency summary: %s", rt.tracker.summary())
        for task in list(rt.background_tasks):
            task.cancel()
        for player in (rt.backchannels, rt.openers):
            if player is not None:
                player.stop()
        if rt.mixer is not None:
            await rt.mixer.aclose()
        if recorder is not None:
            recorder.close()
        close = getattr(backend, "aclose", None)
        if close is not None:
            await close()

    await session.start(agent=CadenceAgent(rt), room=ctx.room)

    if cfg.backchannel_enabled:
        try:
            await start_backchannels(ctx, session, rt, pipeline)
        except Exception:
            log.exception("backchannel audio unavailable; continuing without it")


def main() -> None:
    cli.run_app(server)


if __name__ == "__main__":
    main()
