"""The local conversation loop: ears, Cadence core, brain and mouth wired together.

    microphone -> detector -> Apple dictation -> core -> brain -> Pocket TTS -> speaker

What is decided here, and what is not. The *judgment* (a "hı hı" now? an opener? what to
remember of an interrupted answer? has the pace changed?) belongs to the pure core
(``TurnCoordinator``); this module only feeds it events and carries out its actions. What this
module owns is timing:

* the dictation engine hears audio only while somebody speaks (plus a short pre-roll), and is
  told to close the utterance at each pause, so that its final text is ready as early as possible;
* at the end of the turn the opener plays at once, and the brain starts on the best text so far
  (*speculation*); when the final text arrives it is kept if it says the same, or replaced;
* when voices overlap, playback pauses. A short acknowledgement resumes the queue. A real
  interruption reports the words heard before the pause to the core;
* while nobody speaks, the brain and the mouth are run once every few seconds. macOS puts an
  idle model away when other programs want the memory, and the next turn then waits for it.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from ..actions import Action, Backchannel, ContextNote, Filler, Opener, PaceChanged
from ..coordinator import TurnCoordinator
from ..events import (
    AgentSpeechInterrupted,
    AgentStateChanged,
    ReplyLatencyMeasured,
    UserSpeechEnded,
    UserSpeechStarted,
    UserTranscript,
    UserTurnCommitted,
)
from ..locales import get_locale, listening_for, voice_tr
from ..locales.base import Locale
from ..locales.live import Listening, LocalCopy
from ..markers import PRERENDERED_FUNCTIONS, MarkerFunction
from ..settings import Settings
from . import protocol
from .brains import Brain
from .clips import ClipBank, scale_pcm
from .engines import SpeechToText, TextToSpeech, Transcript
from .mlx_brain import MlxBrain
from .session import DictatedSession, Interruption, SendBytes, SendText, Session
from .turn_end import THRESHOLD, Judge, TurnTaker
from .vad import WINDOW_SAMPLES, SpeechDetector, VadEvent

log = logging.getLogger("cadence.local")

_PREROLL_S = 0.32  # audio kept from before the detector was sure it was speech
_FINALS_TIMEOUT_S = 0.3  # how long to wait for dictation after the turn ended
_AFTER_BACKCHANNEL_S = 1.0  # no opener this soon after a "hı hı"
_KEEP_WARM_S = 2.0  # how often an idle conversation runs its engines once
_PUT_AWAY_S = 0.5  # a round this slow (0.25 s is usual) had to fetch an engine back
_FINISHED_HOLD_S = 0.6  # quiet after which a held pause whose words end a sentence is over
_BYTES_PER_MIC_SECOND = protocol.MIC_RATE * 2


def local_settings() -> Settings:
    """Cadence defaults for the local loop. An opener on every turn sounded like a tic, so it
    is back to the library's rhythm (every other turn, and only when the answer is slow)."""
    return Settings(
        opener_cooldown_turns=1,
        opener_latency_trigger_s=0.5,
        opener_min_user_words=3,
        filler_enabled=False,
    )


def local_locale(language_code: str, local: LocalCopy) -> Locale:
    """The core's language for ``language_code``, opening answers only with ``local.openers``:
    "evet" before the answer to "how are you?" was one of the odd reactions heard on the first
    live try."""
    base = get_locale(language_code)
    markers = {**base.markers, MarkerFunction.OPENER: local.openers}
    return dataclasses.replace(base, markers=markers)


def marker_phrases(locale: Locale) -> list[str]:
    """Every phrase that is played from a pre-rendered clip: backchannels and openers."""
    return [p for f in PRERENDERED_FUNCTIONS for p in locale.markers[f]]


@dataclass(slots=True)
class _Turn:
    """What has been heard in the turn that is open (or has just ended)."""

    finals: list[str] = field(default_factory=list)
    primed: bool = False
    final_received: bool = False
    finals_at_open: int = 0
    volatile: str = ""  # the open utterance, not final yet
    carried: str = ""  # an earlier try of this turn that was cancelled before it was heard
    clause_cursor: int = 0  # how many words of the text the core has already seen as a clause

    def text(self) -> str:
        parts = [self.carried, *self.finals, self.volatile]
        return " ".join(part for part in parts if part).strip()


class Conversation:
    """One connection. Implements what ``build_app`` needs: ``feed_mic``, ``say``, ``aclose``."""

    def __init__(
        self,
        send_bytes: SendBytes,
        send_text: SendText,
        *,
        stt: SpeechToText,
        tts: TextToSpeech,
        brain: Brain,
        detector: SpeechDetector,
        settings: Settings | None = None,
        locale: Locale | None = None,
        listening: Listening | None = None,
        clips: ClipBank | None = None,
        clock: Callable[[], float] = time.monotonic,
        speculative: bool = True,
        barge_in_confirm_s: float = 0.15,
    ) -> None:
        self._clock = clock
        self._stt = stt
        self._brain = brain
        self._tts = tts
        self._clips = clips if clips is not None else ClipBank()
        self._cfg = settings or local_settings()
        self._speculative = speculative
        self._locale = locale or local_locale(voice_tr.COPY.language_code, voice_tr.LOCAL)
        self._listening = listening or listening_for(self._locale)
        self._coordinator = TurnCoordinator(
            self._cfg,
            self._locale,
            backchannel_audio_ready=bool(len(self._clips)),
            listening=self._listening,
        )
        self._raw_send_bytes = send_bytes
        self._clip_sending = False
        self._session = DictatedSession(
            self._send_audio,
            send_text,
            detector=detector,
            synth=tts,
            clock=clock,
            on_vad=self._collect_vad,
            on_interruption=self._on_interruption,
            barge_in_confirm_s=barge_in_confirm_s,
        )
        self._detector = detector
        self._turn_taker: TurnTaker | None = None
        self._vad_events: list[VadEvent] = []
        self._fed_this_frame = False
        self._turn_filler: list[str] = []
        self._underruns = 0
        self._committed = asyncio.Event()  # the end of the user's turn has been decided
        self._backchannel_at = -1e9  # when the last "hı hı" was played
        self._early = False  # the turn was taken at a pause because it was a question
        self._overlap_at = 0.0
        self._pause_at = 0.0
        self._draft_allowed = False  # the pause sounds complete enough to draft
        self._floor_open = False  # Smart Turn wants more quiet, but the answer may start anyway
        self._pause_probability: float | None = None  # Smart Turn's call on this pause
        self._turn = _Turn()
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes = 0
        self._utterance_open = False
        self._reading: asyncio.Task[None] | None = None
        self._warming: asyncio.Task[None] | None = None
        self._finish: asyncio.Task[None] | None = None
        self._transcript_event = asyncio.Event()
        self._reply_id: int | None = None
        self._reply_text = ""  # the text the current reply was started on
        self._reply_alive = False
        self._turn_ended_at: float | None = None
        self._first_audio_pending = False
        self._pace_hint = ""
        self._pending_notes: list[str] = []
        self._pending_filler: list[str] = []
        self._started: tuple[str, tuple[str, ...]] | None = (
            None  # (text, notes) of this turn's reply
        )
        self._marks: dict[str, float] = {}  # this turn's timeline, ms after the speech ended
        self.latencies_ms: list[float] = []  # end of speech -> first audio of the reply
        self.opener_ms: list[float] = []  # end of speech -> opener started

    @property
    def session(self) -> Session:
        return self._session

    @property
    def coordinator(self) -> TurnCoordinator:
        return self._coordinator

    # --- life cycle ---------------------------------------------------------------------------

    def use_turn_judge(self, judge: Judge) -> None:
        """Keep the last eight seconds of this connection in memory for pause scoring."""
        self._turn_taker = TurnTaker(judge)

    async def start(self) -> None:
        await self._stt.start()
        await self._session.send(protocol.turns(own=True))
        self._reading = asyncio.create_task(self._read_transcripts(), name="transcripts")
        for engine in (self._tts, self._brain):
            warm = getattr(engine, "warm_up", None)
            if warm is not None:
                await warm()
        if not len(self._clips):
            await self._clips.prepare(self._tts, marker_phrases(self._locale))
        self._coordinator.backchannel_audio_ready = len(self._clips) > 0
        self._warming = asyncio.create_task(self._keep_warm(), name="keep-warm")
        await self._session.send(protocol.state("listening"))

    async def _keep_warm(self) -> None:
        """Run the engines once every ``_KEEP_WARM_S`` of silence, so that what macOS put away
        comes back before the next turn and not during it."""
        while True:
            await asyncio.sleep(_KEEP_WARM_S)
            answering = self._reply_alive or self._session.playing
            if self._detector.speaking or (answering and not self._session.waiting):
                continue  # a turn is running them; an answer held for the user is not
            started = self._clock()
            try:
                for engine in (self._brain, self._tts):
                    keep = getattr(engine, "keep_warm", None)
                    if keep is not None:
                        await keep()
            except Exception:
                log.exception("a keep-warm round failed: the engines are no longer kept warm")
                return
            took_s = self._clock() - started
            if took_s >= _PUT_AWAY_S:
                log.info(
                    "engines were put away while idle", extra={"back_ms": round(took_s * 1000)}
                )

    async def aclose(self) -> None:
        for task in (self._finish, self._reading, self._warming):
            if task is not None:
                task.cancel()
        await self._session.aclose()
        with contextlib.suppress(Exception):
            await self._stt.aclose()
        for engine in (self._brain, self._tts):
            close = getattr(engine, "aclose", None)
            if close is not None:
                with contextlib.suppress(Exception):
                    await close()

    def note_played(self, message: dict[str, object]) -> None:
        """The page reports how far it has played; a playback that ran dry while the reply was
        still being made is the "voice keeps cutting out" the author heard, so it is logged."""
        dry = message.get("underruns")
        if isinstance(dry, int) and dry > self._underruns:
            if self._reply_alive:
                log.info("playback ran dry mid-reply (%d times so far)", dry)
            self._underruns = dry

    async def say(self, text: str) -> int:
        """Speak ``text`` (benchmarks and the test control)."""
        return await self._session.say(text)

    # --- audio in ----------------------------------------------------------------------------

    def _collect_vad(self, event: VadEvent) -> None:
        # Handle events after the session has paused any overlapping playback.
        self._vad_events.append(event)

    async def feed_mic(self, pcm: bytes) -> None:
        # Apply the pause score before processing any later windows in a large packet.
        step = WINDOW_SAMPLES * 2
        for offset in range(0, len(pcm), step):
            await self._feed_frame(pcm[offset : offset + step])

    async def _feed_frame(self, pcm: bytes) -> None:
        if self._turn_taker is not None and self._detector.speaking:
            self._turn_taker.add([pcm])
        self._fed_this_frame = False
        self._remember(pcm)
        await self._session.feed_mic(pcm)
        events, self._vad_events = self._vad_events, []
        for event in events:
            await self._on_vad(event)
        if self._utterance_open and not self._fed_this_frame:
            await self._stt.feed(pcm)

    def _remember(self, pcm: bytes) -> None:
        self._preroll.append(pcm)
        self._preroll_bytes += len(pcm)
        while self._preroll_bytes - len(self._preroll[0]) > _PREROLL_S * _BYTES_PER_MIC_SECOND:
            self._preroll_bytes -= len(self._preroll.popleft())

    async def _open_utterance(self) -> None:
        """Start dictation on the pre-roll (which includes the frame being handled)."""
        if self._utterance_open:
            return
        self._utterance_open = True
        self._turn.finals_at_open = len(self._turn.finals)
        self._turn.final_received = False
        self._fed_this_frame = True
        for frame in self._preroll:
            await self._stt.feed(frame)

    async def _close_utterance(self) -> None:
        if not self._utterance_open:
            return
        self._utterance_open = False
        await self._stt.end_utterance()

    # --- what the detector says --------------------------------------------------------------

    async def _on_vad(self, event: VadEvent) -> None:
        now = self._clock()
        if event.kind == "start":
            if self._turn_taker is not None:
                self._turn_taker.start(list(self._preroll))
            self._draft_allowed = False
            self._floor_open = False
            self._early = False
            await self._on_speech_start(now)
        elif event.kind == "resume":
            self._draft_allowed = False
            self._floor_open = False
            self._early = False
            await self._take_back_reply()
            await self._open_utterance()
        elif event.kind == "pause":
            self._pause_at = now
            await self._close_utterance()
            self._draft_allowed = await self._can_prepare_reply()
            # A complete answer is already on its way. Reserve a listening sound for
            # pauses where the speaker is likely to continue.
            if (
                not self._session.held
                and (self._turn_taker is None or not self._draft_allowed)
                and await self._backchannel_chance(now)
            ):
                self._backchannel_at = now
            if self._draft_allowed and self._speculative and isinstance(self._brain, MlxBrain):
                # Apple can finalize before the VAD pause. No further transcript will wake us.
                if self._turn.volatile:
                    await self._prepare_draft(self._turn.text())
                elif len(self._turn.finals) > self._turn.finals_at_open:
                    await self._speculate(self._turn.text())
        elif event.kind == "end":
            self._draft_allowed = False
            self._floor_open = False
            await self._close_utterance()
            if not self._session.held:
                self._coordinator.handle(UserSpeechEnded(t=now))
            if self._early:  # a question: the turn was already taken at the pause
                self._early = False
                return
            # The speech ended when the silence began: the detector needed ``end_silence_s`` of it.
            spoke_until = now - self._detector.end_silence_s
            self._finish = asyncio.create_task(self._finish_turn(spoke_until), name="finish-turn")

    async def _can_prepare_reply(self) -> bool:
        """An unfinished intonation keeps the floor, even when a question word came early."""
        if self._turn_taker is None or self._session.held:
            self._floor_open = False
            return True
        probability = await asyncio.to_thread(self._turn_taker.judge)
        if self._coordinator.stay_silent(self._pause_at, self._turn.text()):
            self._floor_open = False
            return True  # Leave a clear aside separate from the next request.
        if probability < 0.8:
            # The pause does not clearly end the turn: keep it open for 1.2 s. When the pause
            # already sounds like a finished line, or the words end a sentence, the answer may
            # be thought up in the wait: nothing is played before the commit.
            self._floor_open = True
            self._pause_probability = probability
            self._detector.time_current_pause(1.2)
            # Dictation may already have the final words (it often does before this judgement),
            # in which case the shortened pause is set here rather than in ``_take``.
            if self._ends_a_sentence(self._turn.text()):
                self._detector.time_current_pause(_FINISHED_HOLD_S)
            log.debug("pause judged p=%.2f", probability)
            return False
        self._floor_open = False
        self._pause_probability = None
        if probability >= 0.95:
            self._detector.time_current_pause(0.32)
        return True

    async def _take_back_reply(self) -> None:
        """The user went on after a pause: a reply that is still being thought up is withdrawn."""
        self._committed.clear()
        if self._reply_alive and not self._session.playing:
            await self._session.interrupt(report=False, clips=False)
            self._reply_alive = False
            self._started = None  # the turn's text will grow: the next try starts from scratch

    async def _on_speech_start(self, now: float) -> None:
        self._committed.clear()
        if self._finish is not None and not self._finish.done():
            self._finish.cancel()  # the user went on talking: the turn is not over
        if self._reply_alive and not self._session.playing:
            # Thinking, nothing heard yet: take the reply back and keep what it was answering.
            await self._session.interrupt(report=False, clips=False)
            self._turn.carried = self._reply_text
        self._reply_alive = False
        self._started = None
        # A listener's agreement does not start a new conversational turn.
        if self._session.held:
            self._overlap_at = now
        else:
            self._coordinator.handle(UserSpeechStarted(t=now))
        await self._session.send(protocol.state("listening"))
        await self._open_utterance()

    async def _backchannel_chance(self, now: float) -> bool:
        """A pause in a long turn is where a "hı hı" belongs. The clause is the words dictation
        has so far (it lags the voice by about 200 ms: the sentence minus its last word). Returns
        whether the core chose a backchannel."""
        words = self._turn.text().split()
        fresh = words[self._turn.clause_cursor :]
        if not fresh:
            return False
        self._turn.clause_cursor = len(words)
        actions = self._coordinator.handle(UserTranscript(t=now, text=" ".join(fresh), final=True))
        log.debug("backchannel decision", extra={"reason": self._coordinator.trace[-1].reason})
        await self._act(actions)
        return any(isinstance(action, Backchannel) for action in actions)

    # --- what the dictation says -------------------------------------------------------------

    async def _read_transcripts(self) -> None:
        async for transcript in self._stt.transcripts():
            self._take(transcript)

    def _take(self, transcript: Transcript) -> None:
        turn = self._turn
        log.debug("dictation update", extra={"kind": transcript.kind})
        self._transcript_event.set()
        if transcript.kind == "volatile":
            turn.volatile = transcript.text
            if (
                self._speculative
                and not turn.primed
                and self._utterance_open
                and not self._session.held
                and isinstance(self._brain, MlxBrain)
                and len(transcript.text.split()) >= 2
                and not self._coordinator.stay_silent(self._clock(), turn.text())
            ):
                self._brain.prime(turn.text())
                turn.primed = True
            return
        turn.final_received = True
        if transcript.text:
            turn.finals.append(transcript.text)
        turn.volatile = ""
        # Dictation may identify an aside after the acoustic score extended the pause.
        if (
            self._turn_taker is not None
            and not self._utterance_open
            and self._coordinator.stay_silent(self._pause_at, turn.text())
        ):
            self._detector.restore_pause_timing()
        if self._floor_open and self._ends_a_sentence(turn.text()):
            # The words end a sentence even though the intonation was not sure: 600 ms of quiet
            # is enough, and the answer is already being thought up. The acoustic score alone is
            # not enough here (a comma reached 0.78 on a mid-sentence pause): only the words.
            self._detector.time_current_pause(_FINISHED_HOLD_S)
        if self._speculative and self._quiet_since_pause():
            # The text is complete about 50 ms before the detector calls the turn over: the brain
            # starts now. If the user goes on, the reply is taken back in ``_take_back_reply``.
            asyncio.get_running_loop().create_task(self._speculate(turn.text()))

    def _quiet_since_pause(self) -> bool:
        """A pause without voice: drafting is allowed while the turn is held open too."""
        if self._utterance_open:
            return False
        return self._draft_allowed or (self._floor_open and self._looks_finished(self._turn.text()))

    def _ends_a_sentence(self, text: str) -> bool:
        """The dictation put a full stop, a question mark or an exclamation at the end."""
        return text.rstrip().endswith(("?", ".", "!"))

    def _looks_finished(self, text: str) -> bool:
        """The pause was judged complete, or the words already end a sentence.

        Smart Turn can call a finished line unfinished (a synthesized voice with a pause before
        the last clause scores 0.02 at the end; measured 2026-12-14). The dictation's own
        sentence punctuation is then the second voice, and it only lets the brain start early:
        the turn stays open for the full quiet either way.
        """
        if self._pause_probability is not None and self._pause_probability >= THRESHOLD:
            return True
        return self._ends_a_sentence(text)

    async def _prepare_draft(self, text: str) -> None:
        """Only in-process inference may start on a partial question at the first pause."""
        if (
            not self._session.held
            and len(text.split()) >= 3
            and self._locale.is_question(text)
            and not self._coordinator.stay_silent(self._clock(), text)
        ):
            await self._draft_reply(text)

    async def _speculate(self, text: str) -> None:
        if not self._quiet_since_pause() or text != self._turn.text():
            return  # the user went on, or newer text has come in
        if (
            self._session.held
            or len(text.split()) < 2
            or self._coordinator.stay_silent(self._clock(), text)
        ):
            return
        if self._draft_allowed:
            await self._draft_reply(text)
        else:
            await self._draft_held_reply(text)
        if (
            self._turn_taker is None
            and len(text.split()) >= 3
            and self._locale.is_question(text)
            and not self._early
        ):
            # A finished question does not need 0.45 s of silence to be recognised as the end of
            # the turn: people answer questions fast. Take the turn now, at the pause.
            self._early = True
            spoke_until = self._pause_at - self._detector.pause_silence_s
            self._finish = asyncio.create_task(self._finish_turn(spoke_until), name="finish-turn")

    # --- the end of a turn -------------------------------------------------------------------

    async def _keep_answer(self, ended_at: float, text: str) -> bool:
        """Keep playback intact for a pause, a request to continue or a listener response."""
        aside = self._coordinator.aside_reason(ended_at, text)
        if self._listening.requests_pause(text):
            await self._session.wait_for_user()
        elif self._listening.requests_resume(text):
            await self._session.resume()
        elif aside is not None or self._listening.is_continuer(text):
            if aside is not None:
                self._coordinator.handle(UserTurnCommitted(t=ended_at, text=text))
            if not self._session.waiting:
                await self._session.resume()
        else:
            return False
        await self._session.send(protocol.caption("user", text, final=True))
        await self._session.send(
            protocol.state("listening" if self._session.waiting else "speaking")
        )
        self._reset_turn()
        return True

    async def _finish_turn(self, ended_at: float) -> None:
        text_now = self._turn.text()
        # Prepare an ordinary answer in parallel with dictation. Keep the speaker,
        # including opener clips, closed until the final words identify the listener.
        if (
            self._turn.volatile
            and not self._session.held
            and self._speculative
            and not self._coordinator.stay_silent(ended_at, text_now)
        ):
            await self._draft_reply(text_now)
        if not text_now or self._turn.volatile:
            await self._wait_for_finals()
        final = self._turn.text()
        if not final:
            # Dictation can retract a partial result. Never revive the rejected words.
            await self._take_back_reply()
            if self._session.held and not self._session.waiting:
                await self._session.resume()
                await self._session.send(protocol.state("speaking"))
            self._reset_turn()
            return
        quiet = self._coordinator.stay_silent(ended_at, final)
        if self._session.held:
            if await self._keep_answer(ended_at, final):
                return
            cut = await self._session.interrupt()
            if (
                cut is not None
                and cut.speech_id == self._reply_id
                and isinstance(self._brain, MlxBrain)
            ):
                await self._brain.keep_heard(cut.spoken_text)
            self._coordinator.handle(UserSpeechStarted(t=self._overlap_at))
            self._coordinator.handle(UserSpeechEnded(t=ended_at))
        actions = self._coordinator.handle(UserTurnCommitted(t=ended_at, text=final))
        await self._session.send(protocol.caption("user", final, final=True))
        if quiet:
            await self._take_back_reply()
            self._reset_turn()
            await self._session.send(protocol.state("listening"))
            return
        self._turn_ended_at = ended_at
        self._marks = {}
        self._mark("turn_committed")
        self._first_audio_pending = True
        await self._session.send(protocol.state("thinking"))
        await self._act(actions)
        notes, self._pending_notes = self._pending_notes, []
        if self._pace_hint:
            notes.append(self._pace_hint)
        self._turn_filler, self._pending_filler = self._pending_filler, []
        self._mark("finals_in")
        await self._ensure_reply(final, notes)
        self._committed.set()
        self._reset_turn()

    async def _wait_for_finals(self) -> None:
        """Until the dictation has nothing left to finalize (it follows the voice by about 200 ms).
        An explicit empty final retracts the partial text and ends the wait immediately."""
        deadline = self._clock() + _FINALS_TIMEOUT_S
        while (left := deadline - self._clock()) > 0:
            if self._turn.final_received and not self._turn.volatile:
                return
            self._transcript_event.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._transcript_event.wait(), left)

    def _mark(self, name: str) -> None:
        """Record when a stage of the turn happened, in ms after the user stopped speaking."""
        if self._turn_ended_at is not None and name not in self._marks:
            self._marks[name] = round((self._clock() - self._turn_ended_at) * 1000)

    def _reset_turn(self) -> None:
        self._turn = _Turn()
        self._floor_open = False
        self._pause_probability = None

    # --- what the core decided ---------------------------------------------------------------

    async def _act(self, actions: list[Action]) -> None:
        for action in actions:
            match action:
                case Backchannel(text=text):
                    await self._clip(text, self._cfg.backchannel_volume)
                case Opener(text=text):
                    if self._clock() - self._backchannel_at < _AFTER_BACKCHANNEL_S:
                        continue  # a "hı hı" just played: a second sound on top of it is noise
                    pcm = self._clips.get(text)
                    if (
                        pcm is None
                        or len(pcm) > 2 * protocol.SPEAKER_RATE * self._opener_budget_s()
                    ):
                        continue
                    if await self._clip(text, self._cfg.opener_volume) and self._turn_ended_at:
                        self.opener_ms.append((self._clock() - self._turn_ended_at) * 1000)
                        self._mark("opener")
                case Filler(text=text):
                    self._pending_filler.append(text)
                case ContextNote(text=text):
                    self._pending_notes.append(text)
                case PaceChanged(hint=hint):
                    self._pace_hint = hint
                case _:
                    pass

    def _opener_budget_s(self) -> float:
        """Fit a whole clip into the silence left after endpointing and dictation."""
        if isinstance(self._brain, MlxBrain) and self._brain.draft_ready:
            return 0.0
        expected = self._coordinator.expected_latency_s()
        if self._turn_ended_at is None or (expected is None and not self._reply_alive):
            return 0.4
        if expected is None:
            # A draft is already running on a cold turn. Protect the fast-reply window.
            expected = self._cfg.opener_latency_trigger_s
        elapsed = self._clock() - self._turn_ended_at
        return min(0.4, max(0.0, expected - elapsed))

    async def _clip(self, text: str, volume: float) -> bool:
        pcm = self._clips.get(text)
        if pcm is None:
            return False
        self._clip_sending = True
        try:
            await self._session.play_clip(scale_pcm(pcm, volume))
        finally:
            self._clip_sending = False
        return True

    # --- the reply ---------------------------------------------------------------------------

    async def _draft_reply(self, text: str) -> None:
        """Predict the hint at the detector's deadline. Resume notes last one turn only."""
        deadline = self._pause_at + self._detector.end_silence_s - self._detector.pause_silence_s
        hint = self._coordinator.preview_pace_hint(deadline, text)
        if hint is None:
            hint = self._pace_hint
        log.debug("draft text=%r hint=%r deadline=%.3f", text, hint, deadline)
        await self._ensure_reply(text, [hint] if hint else [])

    async def _draft_held_reply(self, text: str) -> None:
        """A pause held open by Smart Turn: no pace is measured at the commit, the hint stands.

        ``_draft_reply`` projects the hint at the detector's deadline. With a held pause that
        deadline is 1.2 s away and the projection reads the quiet as speech, so it invents a
        pace change the commit never announces, and the draft is thrown away at the commit.
        Keeping the current hint lets the commit reuse it.
        """
        hint = self._pace_hint
        await self._ensure_reply(text, [hint] if hint else [])

    async def _ensure_reply(self, text: str, notes: list[str]) -> None:
        """Reuse only an exact match, including any new instructions at commit."""
        if self._started == (text, tuple(notes)):
            log.debug("reply reused text=%r", text)
            return
        log.debug("reply restarted text=%r notes=%r was=%r", text, notes, self._started)
        self._started = (text, tuple(notes))
        self._reply_text = text
        self._coordinator.handle(AgentStateChanged(t=self._clock(), state="thinking"))
        self._reply_id = await self._session.speak(self._pieces(text, notes))
        self._reply_alive = True  # after ``speak``: it cancels the reply it replaces

    async def _pieces(self, text: str, notes: list[str]) -> AsyncIterator[str]:
        self._coordinator.handle(AgentStateChanged(t=self._clock(), state="speaking"))
        reply = (
            self._brain.reply_when_ready(text, notes, self._committed)
            if isinstance(self._brain, MlxBrain)
            else self._brain.reply(text, notes)
        )
        self._mark("brain_started")
        first = True
        try:
            async for piece in reply:
                if first:
                    first = False
                    self._mark("first_piece")
                    # The reply may be ready before the turn is over (it starts on the text as
                    # soon as dictation has it). Nothing is said until the turn is committed: a
                    # person who pauses to think must not be talked over.
                    await self._committed.wait()
                    for line in self._turn_filler:
                        yield line
                yield piece  # the mouth starts first; the caption is for the screen only
                await self._session.send(protocol.caption("agent", piece, final=True))
        finally:
            self._reply_alive = False
            self._coordinator.handle(AgentStateChanged(t=self._clock(), state="listening"))
            aclose = getattr(reply, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()

    async def _send_audio(self, pcm: bytes) -> None:
        if self._first_audio_pending and not self._clip_sending and self._turn_ended_at:
            self._first_audio_pending = False
            latency = self._clock() - self._turn_ended_at
            self.latencies_ms.append(latency * 1000)
            self._mark("first_audio")
            log.info("turn timeline (ms after speech end): %s", self._marks)
            self._coordinator.handle(
                ReplyLatencyMeasured(t=self._clock(), latency_ms=latency * 1000)
            )
        await self._raw_send_bytes(pcm)

    def _on_interruption(self, cut: Interruption) -> None:
        log.info("speech interrupted", extra={"heard_s": cut.heard_s})
        self._coordinator.handle(
            AgentSpeechInterrupted(t=self._clock(), spoken_text=cut.spoken_text)
        )
        self._coordinator.handle(AgentStateChanged(t=self._clock(), state="listening"))
        self._reply_alive = False
        self._turn.carried = ""


__all__ = ["Conversation", "local_locale", "local_settings", "marker_phrases"]
