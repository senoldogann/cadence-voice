"""Gemini Live as the whole front: it hears the microphone and speaks back, natively.

Why: a cascade (speech to text, a text model, text to speech) loses what makes talk human:
the tone, the "hmm" while thinking, a laugh, the exact moment to stop when cut in on. A
speech-to-speech model does those by itself. Measured on 2026-12-03 in Turkish
(``local/probe_gemini_live.py``): first audio 490 to 680 ms after a text turn, colloquial
answers ("Hmm, tamam...", "Valla kıyamam...").

Free tier (``GEMINI_API_KEY`` in ``.env``, a project without billing): no charge, but Google may
use the conversation to improve its products. The audio of the microphone leaves this Mac, and
with the addressee judge turned on (``addressee.py``, opt-in) some lines and the last few
lines of the conversation go as text to a Gemini text model too.

Real work (calendar, mail, files, the web) is not done here: the model calls the host's tool
(``LiveCopy.tool_name``, ``ask_dot`` for Dot) as a non-blocking function, keeps talking, and the
host's ``work`` answer is handed back to it when it is idle.
The page protocol is the same as the local loop's (16 kHz mic in, 24 kHz speech out, ``stop``).
If Google closes the session (``goAway``, a dropped socket) the bridge opens a new one, so the
page never sits in a dead "listening".
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import json
import logging
import os
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import aiohttp

from ..locales import voice_tr
from ..locales.live import LiveCopy
from . import addressee, protocol, turn_end
from .addressee import AddresseeJudge, Verdict
from .speech_gate import SpeechGate

log = logging.getLogger("cadence.local")

# The key goes in a header, never in the URL: aiohttp puts the URL in handshake errors and logs.
URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_MODEL = "gemini-4-live"
#: The voices the page can switch between (the author picked them by ear on 2026-12-02).
DEFAULT_VOICES = ("Kore", "Charon")  # female, male
ACKS = Path(__file__).parent / "static" / "acks"
SILENCE_MS = int(os.environ.get("CADENCE_GEMINI_SILENCE_MS", "300"))  # end of turn after this
RECONNECTS = 3  # new sessions opened in a row before giving up
# Speech this soon after a hand-over is the same sentence going on (Smart Turn hears all of it).
GOES_ON_S = 2.0
# A voice under Dot's own: Dot pauses on the page at once, and Google hears nothing yet. Google
# drops an answer for good the moment it is told the user spoke, and its next answer starts
# afresh: that restart is the seam a listener hears. So the bridge decides first. Still talking
# YIELD_CONFIRM_MS after the gate opened is a turn (Google gets all of it then); quiet for
# YIELD_DISMISS_MS before that was a "hı hı", "evet" or a cough, and Dot goes on from the last
# word gap. A single short word ("dur.") is taken for a backchannel too.
YIELD_CONFIRM_MS = 600
# A sustained second run of confident speech can yield sooner. Keep the longer
# path for hesitant speech and never treat the release silence as evidence.
YIELD_STRONG_MS = 320
YIELD_DISMISS_MS = 300
YIELD_MAX_MS = 2000
PAGE_BUSY_S = 0.3  # the page reported playing this recently: Dot is still audible
# "" leaves Google's default, which its Live API thinking page gives as the low-latency choice for
# gemini-4-live ("omit thinking_level or set MINIMAL"). Checked 2026-12-04: a setup with MINIMAL,
# minimal or LOW is accepted (an earlier note here said MINIMAL was refused; no longer so).
# Measured 2026-12-03 (8 turns x 2 runs each): default p50 949 / 1035 ms, low 1104 / 1007 ms,
# no gain, so the default stays.
THINKING = os.environ.get("CADENCE_GEMINI_THINKING", "")


def work_tool(copy: LiveCopy) -> dict[str, Any]:
    """The one function the model may call to hand real work to the host."""
    return {
        "name": copy.tool_name,
        "description": copy.tool_description,
        "parameters": {
            "type": "OBJECT",
            "properties": {"request": {"type": "STRING", "description": copy.tool_request}},
            "required": ["request"],
        },
        "behavior": "NON_BLOCKING",
    }


ASK_DOT = work_tool(voice_tr.COPY)

StatusSink = Callable[[str], Awaitable[None]]
# work(request, on_status): the host's result; each status line it says while it works goes to
# on_status, so the voice can tell the user what is happening instead of sitting silent.
WorkHandler = Callable[[str, StatusSink | None], Awaitable[str]]
# A progress line becomes an intermediate tool response (willContinue) that makes the model say a
# short sentence. Lines are timed by a shared silence, not by the clock: neither Dot nor the user
# talking (the user's own talk is no gap to fill). A line with news (the first one, or Dot's newest
# status) goes once that silence lasts WORK_QUIET_S; a line with no news (``LiveCopy.work_waiting``)
# waits longer each time: WORK_WAITING_S, then twice that, up to WORK_WAITING_MAX_S. A line the
# model has not spoken gets one retry at most, then nothing more until Dot is heard. A task gets
# WORK_WAITING_LINES_MAX lines with no news; Dot's own statuses are never capped, so news late in
# a long task is still told. Measured on 2026-12-04 (cadence-bench tr-work, an 8 s task): the
# first line waiting 3.5 s on the clock left 3.2 s of dead air.
WORK_QUIET_S = float(os.environ.get("CADENCE_WORK_QUIET_S", "0.6"))
WORK_WAITING_S = 2.5
WORK_WAITING_MAX_S = 10.0
WORK_WAITING_LINES_MAX = 3
WORK_TICK_S = 0.1  # how often the quiet is checked
# An answer dropped up to its end (half a sentence's, or one for someone else) is let through
# again once DROP_MAX_S pass with none of its audio, even if Google never closes it, so a long
# dropped answer never turns audible mid-sentence. Limit: each dropped piece restarts the timer, so
# if Google never closes it and the next answer starts within DROP_MAX_S, that answer is muted too.
DROP_MAX_S = 6.0
# The addressee judge (``addressee.py``) on a line that opens with one word and a comma: it is
# asked once the line has JUDGE_AFTER_WORDS words after that one, or when the turn is handed
# over, whichever comes first, so its answer (0.5 to 1 s) can be in before the model's first
# audio (about 1 s after the hand-over; measured on the free tier: 6 of 17 verdicts were). An
# answer still out then holds that first audio at most JUDGE_HOLD_MS; later than that, the line
# is answered as if there were no judge. Only a verdict on the whole line drops an answer: a
# line that grew after it was asked is asked again once the user is done (at the hand-over and
# on each transcript piece after it), JUDGE_ASKS_MAX requests a line at most; and a line that
# names the assistant anywhere is never dropped. With Google's
# turn-taking, which shows no hand-over and sends the transcript in pieces a few ms apart, the
# line is asked about (whatever its length, "Emir, gel bak" too) once no new piece came for
# JUDGE_SETTLE_MS: one request per pause, not one per piece, so the free tier's per-minute limit
# is not spent in a burst. A line still growing at the answer's first audio is not asked about
# then: no verdict could be in time, and waiting for it would only hold that audio.
JUDGE_AFTER_WORDS = 3
JUDGE_HOLD_MS = 150
JUDGE_ASKS_MAX = 3
JUDGE_SETTLE_MS = 200


def persona_text(copy: LiveCopy, with_work: bool) -> str:
    """The persona, with the copy's talk-only note when no work tool is declared."""
    if with_work or not copy.no_work:
        return copy.persona
    return f"{copy.persona}\n\n{copy.no_work}"


def setup_message(
    model: str,
    voice: str | None,
    *,
    with_work: bool,
    resume: str | None = None,
    own_turns: bool = False,
    copy: LiveCopy = voice_tr.COPY,
) -> dict[str, Any]:
    generation: dict[str, Any] = {"responseModalities": ["AUDIO"]}
    if THINKING:
        # Reasoning tokens come before the first audio token: every bit of thinking is silence.
        generation["thinkingConfig"] = {"thinkingLevel": THINKING}
    if voice:
        generation["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}},
            "languageCode": copy.language_code,
        }
    setup: dict[str, Any] = {
        "model": f"models/{model}",
        "generationConfig": generation,
        "systemInstruction": {"parts": [{"text": persona_text(copy, with_work)}]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        # The default end-of-turn wait answered about 1 s after the user stopped and took about
        # 300 ms to go quiet when cut in on (2026-12-03, local/bench_loop_e2e.py --port 18782).
        "realtimeInputConfig": {
            "automaticActivityDetection": {
                "startOfSpeechSensitivity": "START_SENSITIVITY_HIGH",
                "endOfSpeechSensitivity": "END_SENSITIVITY_HIGH",
                "prefixPaddingMs": 20,
                "silenceDurationMs": SILENCE_MS,
            }
        },
        # Handles arrive in sessionResumptionUpdate; a new session opened with the last one
        # carries on the same conversation instead of starting from nothing.
        "sessionResumption": {"handle": resume} if resume else {},
    }
    if own_turns:
        # The bridge says when the user starts and stops (turn_end.py): Google's detector is off.
        setup["realtimeInputConfig"] = {"automaticActivityDetection": {"disabled": True}}
    if with_work:
        setup["tools"] = [{"functionDeclarations": [work_tool(copy)]}]
    return {"setup": setup}


def setup_refusal(message: aiohttp.WSMessage) -> str:
    """Why Google refused the setup, in Google's own words, for the log and the page.

    A refused setup arrives either as a close frame (its code and reason, e.g. 1007 with
    "Invalid JSON payload received. Unknown name ...") or as a message carrying an error
    payload instead of ``setupComplete``. Both used to be thrown away, leaving only
    "refused the setup" to act on. The detail is capped: it is shown to the owner.
    """
    if message.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
        reason = str(message.extra or "").strip()
        return f"close {message.data}: {reason}" if reason else f"close {message.data}"
    if message.type is aiohttp.WSMsgType.ERROR:
        return f"socket error: {message.data}"
    text = message.data if isinstance(message.data, str) else repr(message.data)
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            parts = [str(error[key]) for key in ("code", "status", "message") if error.get(key)]
            if parts:
                return ": ".join(parts)[:300]
        if isinstance(error, str) and error:
            return error[:300]
    return text.strip()[:300] or f"an empty {message.type.name.lower()} message"


def load_turn_judge() -> turn_end.Judge | None:
    """Smart Turn, loaded before the server takes a call (~0.1 s; the first run downloads 8.7 MB).
    None leaves the turns to Google: ``CADENCE_GEMINI_TURN=google``, or a model that cannot be
    fetched or loaded (offline on the first run)."""
    if os.environ.get("CADENCE_GEMINI_TURN", "smart") == "google":
        return None
    try:
        turn_end.fetch_model()  # once, into the user cache, checked against its sha256
        judge = turn_end.SmartTurn()
    except Exception as error:
        log.warning("Smart Turn did not load (%s); Google ends the turns", error)
        return None
    log.info("Smart Turn decides when the user is done")
    return judge


class GeminiLiveConversation:
    """One page connection bridged to one Gemini Live session (re-opened if Google drops it)."""

    # A line surely for someone else (``Listening.calls_someone_else``: "Oğlum, dişlerini fırçala.",
    # no question, Dot not named) gets no answer, whatever the model chose, unless the model asked
    # for work on it. Ambiguous calls (abi, abla, canım, a question) are left to the model. The
    # bench's bare arm has no such rule.
    QUIET_FOR_OTHERS = True

    def __init__(
        self,
        send_bytes: Callable[[bytes], Awaitable[None]],
        send_text: Callable[[str], Awaitable[None]],
        *,
        model: str = DEFAULT_MODEL,
        voice: str | None = None,
        work: WorkHandler | None = None,
        speech_gate: SpeechGate | None = None,
        turn_judge: turn_end.Judge | None = None,
        copy: LiveCopy = voice_tr.COPY,
        api_key: str | None = None,
        addressee_judge: AddresseeJudge | None = None,
    ) -> None:
        self._copy = copy
        self._api_key = api_key  # None: GEMINI_API_KEY from the environment
        # Asked whom a line opening with "Name," is for (None: no judge, nothing dropped by it).
        self._addressee = addressee_judge
        self._judgement: asyncio.Task[Verdict] | None = None  # for the current line
        self._judged_line = ""  # the line, as it stood, that the judgement is about
        self._judge_asks = 0  # requests made for the current line
        # Google's turn-taking: the request waiting for the line to stand still (JUDGE_SETTLE_MS)
        self._settle: asyncio.TimerHandle | None = None
        self._history: deque[tuple[str, str]] = deque(maxlen=addressee.CONTEXT_LINES)
        self._judging: set[asyncio.Task[Verdict]] = set()  # verdicts out, for aclose
        self._gate = speech_gate  # made on the first microphone frame (loads Silero)
        # With a judge (Smart Turn) the bridge decides when the user is done, not Google.
        self._own_turns = turn_judge is not None
        self._turn = turn_end.TurnTaker(turn_judge) if turn_judge is not None else None
        self._turn_open = False
        self._handed_over_at = -1e9  # monotonic time the last turn was handed to Google
        # windows heard after a hand-over while the gate stays open (~200 ms, more than the
        # 5 or 6 windows the gate needs to call a voice)
        self._held: deque[bytes] = deque(maxlen=7)
        self._turn_ended_at: float | None = None  # for the log: how long Google took to answer
        self._first_message_ms: float | None = None  # hand-over to Google's first message after it
        self._contest_ms: int | None = None  # ms since a voice came in under Dot's, undecided
        self._contest_audio: list[bytes] = []  # what that voice said, for Google if it is a turn
        # the voice under Dot's came within GOES_ON_S of a hand-over: if it is a turn, it is the
        # same sentence going on (the turn reopens), not a new one
        self._contest_goes_on = False
        self._page_busy_at = -1e9  # monotonic time the page last reported Dot's voice playing
        self._send_bytes = send_bytes
        self._send_text = send_text
        self._model = model
        self._voice = voice
        self._work = work
        self._http: aiohttp.ClientSession | None = None
        self._ws: Any = None  # aiohttp.ClientWebSocketResponse, or a fake in the tests
        self._reader: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._calls: dict[str, asyncio.Task[None]] = {}  # work calls in flight, by call id
        self._closed = False
        self._speaking = False
        self._muted = False  # after an interruption: drop the cut answer's late audio
        self._drop_answer = False  # muted until the answer's own turnComplete, not the user's words
        # The user went on after a hand-over before Dot was heard: Google may still answer the
        # half sentence. Its audio is held back while the user talks (``_stale_seen``: some came).
        self._hold_reply = False
        self._stale_seen = False
        # monotonic time of the drop's start or of its last dropped audio: DROP_MAX_S runs from it
        self._dropped_audio_at = 0.0
        # a later work call lifts the drop: it was for a line that called someone else, or for
        # the answer to half a sentence (a call after the hand-over is the whole sentence's)
        self._drop_lifts_on_call = False
        self._line_called_tool = False  # the user's current line made the model ask for work
        self._speech_id = 0
        self._underruns = 0
        self._resume: str | None = None  # the latest session resumption handle
        self._session = 0  # counts sessions, so a tool answer never goes to a newer one
        self._heard: list[str] = []
        self._said: list[str] = []
        # The last answer's words, each with how much of its audio had come in by then, and how
        # much is still queued on the page: what the user heard when they cut in.
        self._said_at: list[tuple[float, str]] = []
        self._answer_ms = 0.0
        self._page_queued_ms = 0.0

    # --- connection ----------------------------------------------------------------------

    async def start(self) -> None:
        await self._connect()
        folder = self._voice or "default"
        if (ACKS / folder / "index.json").is_file():  # clips in the voice that answers, or none
            await self._send_text(protocol.acks(folder))
        await self._send_text(protocol.listening(self._copy.listening.as_message()))
        # who decides a cut-in: the bridge (it sends `resume` or `stop`) or Google (`stop` only)
        await self._send_text(protocol.turns(own=self._own_turns))
        await self._send_text(protocol.state("listening"))

    async def _connect(self) -> None:  # pragma: no cover - opens a socket to Google
        if self._http is None:
            self._http = aiohttp.ClientSession()
        headers = {"x-goog-api-key": self._api_key or os.environ["GEMINI_API_KEY"]}
        began = time.monotonic()
        try:
            self._ws = await self._http.ws_connect(URL, headers=headers, heartbeat=20)
            # a TLS + WebSocket handshake is about two round trips: the network's share of a reply
            log.info("Gemini Live handshake %.0f ms", (time.monotonic() - began) * 1000)
        except aiohttp.WSServerHandshakeError as error:
            raise RuntimeError(
                f"Gemini Live refused the connection (HTTP {error.status})"
            ) from None
        try:
            await self._ws.send_str(json.dumps(self._setup()))
            reply = await self._ws.receive(timeout=15)
            if "setupComplete" not in str(reply.data):
                detail = setup_refusal(reply)
                log.warning("Gemini Live refused the setup: %s", detail)
                raise RuntimeError(f"Gemini Live refused the setup ({detail})")
        except BaseException:
            await self._ws.close()  # no half-open socket left behind
            raise
        self._session += 1
        log.info("Gemini Live session ready %.0f ms", (time.monotonic() - began) * 1000)
        self._reader = asyncio.create_task(self._read(), name="gemini-live-read")

    def _setup(self) -> dict[str, Any]:
        """The first message of each session (a benchmark's bare baseline overrides it)."""
        return setup_message(
            self._model,
            self._voice,
            with_work=self._work is not None,
            resume=self._resume,
            own_turns=self._own_turns,
            copy=self._copy,
        )

    async def _read(self) -> None:
        ws = self._ws
        try:
            async for message in ws:
                if message.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    break
                await self._handle(json.loads(message.data))
        except Exception as error:
            log.warning("Gemini Live connection failed: %s", type(error).__name__)
        with contextlib.suppress(Exception):
            await ws.close()
        await self._lost()

    async def _lost(self) -> None:
        """The session ended under us: silence the page, then open a new session."""
        await self._send_text(protocol.stop())
        self._muted = self._drop_answer = self._drop_lifts_on_call = False
        self._hold_reply = self._stale_seen = False
        self._forget_judgement()
        self._turn_open = False  # the new session starts with no turn of ours open
        self._held.clear()
        self._contest_ms, self._contest_audio = None, []
        await self._end_speech()
        if self._closed:
            return
        for attempt in range(1, RECONNECTS + 1):
            try:
                log.info("Gemini Live session ended; opening a new one (%d)", attempt)
                await self._connect()
                return
            except Exception as error:
                log.warning("Gemini Live reconnect failed: %s", type(error).__name__)
                await asyncio.sleep(attempt)
        log.error("Gemini Live is unreachable; reload the page to try again")
        await self._send_text(protocol.caption("agent", self._copy.unreachable, final=True))

    # --- page side -----------------------------------------------------------------------

    async def feed_mic(self, pcm: bytes) -> None:
        if self._ws is None or self._ws.closed:
            return
        if self._gate is None:
            self._gate = SpeechGate()
        gated = self._gate.feed(pcm, dot_speaking=self._speaking)
        if gated.opened or gated.closed:
            # the page lowers Dot's voice at once (Google's `stop` follows if it is a real turn)
            # and times its listening sounds by the user's real speech, not by any sound
            await self._send_text(protocol.gate(is_open=gated.opened))
        if not self._own_turns:
            await self._send_audio(gated.audio)
            return
        turn = self._turn
        if turn is None:
            return
        # Our own turns: Google hears audio only inside a turn we opened, and the turn ends when
        # Smart Turn hears the user finish (or after FALLBACK_MS of quiet).
        # A turn opens when the gate opens on a voice, or when the user goes on after a pause we
        # took for the end (the gate still open, and the recent windows meet its own opening
        # rule: a voice, not a single loud blip), so the rest of the sentence reaches Google.
        # Google does not drop an answer it has begun for this (measured 2026-12-04), which is
        # why turn_end.CHECK_MS waits past a comma's pause.
        audio = gated.audio
        if self._contest_ms is not None:
            self._contest_audio.extend(audio)
            self._contest_ms += len(pcm) * 1000 // 32000
            if gated.quiet_ms >= YIELD_DISMISS_MS:
                log.info("a short sound under Dot's voice (%d ms); Dot goes on", self._contest_ms)
                self._contest_ms, self._contest_audio = None, []
                await self._send_text(protocol.resume())
                return
            strong = self._gate.strong_speech_ms >= YIELD_STRONG_MS
            enough = self._contest_ms >= YIELD_CONFIRM_MS or (
                self._contest_ms >= YIELD_STRONG_MS and strong
            )
            if self._contest_ms < YIELD_MAX_MS and not (enough and gated.quiet_ms == 0):
                return
            log.info("the user took the floor (%d ms); Dot's answer is dropped", self._contest_ms)
            audio, self._contest_ms, self._contest_audio = self._contest_audio, None, []
            await self._send_text(protocol.stop())  # the page is already quiet; drop the rest
            # whatever Google still sends of the answer that was cut; if it had already sent it
            # all (the page was playing the end), it sends no `interrupted` and the next audio
            # is the new answer
            if self._contest_goes_on:
                # the sentence went on after a pause: Smart Turn hears all of it, not half; the
                # answer to its first half is dropped up to its turnComplete, as on a reopen
                log.info("the user went on after the turn was handed over; it opens again")
                if self._speaking:
                    self._drop()
                else:  # the page played the end of an answer Google had finished sending
                    self._muted = self._drop_answer = self._drop_lifts_on_call = False
                await self._end_speech()
            else:
                self._muted = self._speaking
                await self._end_speech()
                # a new line: what Google transcribed of the old one (it can come late, while Dot
                # answered it) never joins it, nor does a verdict on it
                await self._close_heard_line()
                turn.start([])
            self._held.clear()
            self._turn_open = True
            await self._realtime({"activityStart": {}})
            await self._tell_what_was_heard()
        elif not self._turn_open and gated.opened and self._dot_audible():
            # Also within GOES_ON_S of a hand-over: a noise as Dot starts answering (a buzz, the
            # rest of Dot's own voice the phone's echo cancellation let through) cut every answer
            # when any sound there reopened the turn at once (2026-12-07, Dot Next). A sentence
            # that really goes on holds YIELD_CONFIRM_MS and reopens the same turn, all of it.
            self._contest_ms, self._contest_audio = 0, list(audio)
            self._contest_goes_on = time.monotonic() - self._handed_over_at < GOES_ON_S
            return
        if not self._turn_open and self._gate.open and not gated.opened:
            # the gate is still open after a hand-over: hold the last windows, so a voice that
            # comes back reaches Google from its first syllable, not from the window that
            # proved it a voice
            self._held.extend(audio)
        went_on = (
            self._gate.open
            and gated.quiet_ms == 0
            and self._gate.voiced(dot_speaking=self._speaking)
        )
        if not self._turn_open and went_on and self._dot_audible():
            # the gate stayed open over the hand-over and a sound comes back under Dot's answer:
            # it is weighed like a voice that opens the gate under Dot's (the held windows are
            # its start), so a noise does not cut the answer either
            # No new gate edge reached the page after the previous hand-over.
            await self._send_text(protocol.gate(is_open=True))
            self._contest_ms, self._contest_audio = 0, list(self._held)
            self._contest_goes_on = time.monotonic() - self._handed_over_at < GOES_ON_S
            self._held.clear()
            return
        if not self._turn_open and (gated.opened or went_on):
            reopened = time.monotonic() - self._handed_over_at < GOES_ON_S
            if reopened:
                # the sentence goes on after a pause: Smart Turn hears all of it, not half
                log.info("the user went on after the turn was handed over; it opens again")
            else:
                turn.start([])
                # a new line: the last one is closed, even if Google never closed it (a line Dot
                # stayed silent on may get no turnComplete), so its words never join this one's
                await self._close_heard_line()
            if not gated.opened:
                audio = list(self._held)  # these windows include this call's
            self._held.clear()
            self._turn_open = True
            if self._dot_audible():
                # Dot answered half a sentence: the page drops it. Google usually sends
                # `interrupted` for the new activityStart (probe_manual_turn, 4 of 4); if it
                # finishes the answer instead, its rest is dropped here up to its turnComplete,
                # the user's words or not.
                await self._send_text(protocol.stop())
                if self._speaking:
                    self._drop()
                else:  # the page played the end of an answer Google had finished sending
                    self._muted = self._drop_answer = self._drop_lifts_on_call = False
                await self._end_speech()
            elif reopened:
                # nothing heard yet, but an answer to the first half may be on its way: it must
                # not start under the user's voice (cadence-bench tr-midpause-600, 2026-12-04)
                self._hold_reply, self._stale_seen = True, False
            await self._realtime({"activityStart": {}})
        if not self._turn_open:
            return
        await self._send_audio(audio)
        turn.add(audio)
        probability = None
        if turn.needs_judgement(gated.quiet_ms):
            try:
                probability = await asyncio.to_thread(turn.judge)
            except Exception as error:  # the call goes on: the silence rule ends the turn
                log.warning("Smart Turn failed (%s); this turn ends after silence", error)
        verdict = turn.decide(gated.quiet_ms, probability)
        if probability is not None and not verdict.end:
            log.info("a pause judged P(complete) %.2f at quiet %d ms", probability, gated.quiet_ms)
        if verdict.end:
            self._turn_open = False
            self._handed_over_at = self._turn_ended_at = time.monotonic()
            self._first_message_ms = None
            if self._hold_reply and self._stale_seen:
                # the half sentence's answer had begun: drop the rest of it, up to its own
                # turnComplete; the answer to the whole sentence follows, and its work call
                # ends the drop if Google never closed the half answer before it
                log.info("an answer to half the sentence came while the user went on; dropped")
                self._drop(lifts_on_call=True)
            elif not self._drop_answer:
                # Google cut the old answer at our activityStart (`interrupted`): what comes
                # after this hand-over is the answer to it, even if no words of the user's were
                # transcribed in between to lift the mute
                self._muted = False
            self._hold_reply = self._stale_seen = False
            await self._realtime({"activityEnd": {}})
            self._maybe_judge(handed_over=True)
            log.info(
                "turn over (%s, P(complete) %s, quiet %d ms)",
                verdict.reason,
                "-" if verdict.probability is None else f"{verdict.probability:.2f}",
                gated.quiet_ms,
            )

    async def _send_audio(self, chunks: list[bytes]) -> None:
        for chunk in chunks:
            audio = {"data": base64.b64encode(chunk).decode(), "mimeType": "audio/pcm;rate=16000"}
            await self._realtime({"audio": audio})

    async def _realtime(self, message: dict[str, Any]) -> None:
        if self._ws is None or self._ws.closed:
            return
        with contextlib.suppress(ConnectionResetError):
            await self._ws.send_str(json.dumps({"realtimeInput": message}))

    async def _tell_what_was_heard(self) -> None:
        """Gemini keeps the whole answer it generated, though it streams ahead of the speaker:
        tell it where the user stopped hearing, so it goes on from there and never claims what
        was not heard (probe_heard_note.py: 2 of 2 picked up at the heard point with the note,
        0 of 2 without)."""
        heard_ms = self._answer_ms - self._page_queued_ms
        heard = "".join(text for at, text in self._said_at if at <= heard_ms).strip()
        said = "".join(text for _, text in self._said_at).strip()
        self._said_at = []
        if not said or heard == said:
            return
        note = self._copy.heard_note.format(heard=heard or "…")
        turn = {"role": "user", "parts": [{"text": note}]}
        log.info("the user heard %d of %d characters of the cut answer", len(heard), len(said))
        if self._ws is None or self._ws.closed:
            return
        with contextlib.suppress(ConnectionResetError):
            body = {"clientContent": {"turns": [turn], "turnComplete": False}}
            await self._ws.send_str(json.dumps(body))

    async def _close_heard_line(self) -> None:
        self._line_called_tool = False  # the next line is weighed afresh
        self._forget_judgement()  # a verdict still out is for this line, not the next
        if self._heard:
            line = "".join(self._heard)
            self._history.append(("user", line.strip()))
            await self._send_text(protocol.caption("user", line, final=True))
            self._heard = []

    def _forget_judgement(self) -> None:
        self._judgement, self._judged_line, self._judge_asks = None, "", 0
        self._cancel_settle()

    def _cancel_settle(self) -> None:
        if self._settle is not None:
            self._settle.cancel()
            self._settle = None

    def _settled(self) -> None:
        """Google's turn-taking: no new transcript piece for JUDGE_SETTLE_MS."""
        self._settle = None
        self._maybe_judge(handed_over=True)

    def _skip_unsettled_line(self) -> None:
        """Google's turn-taking, at the answer's first audio: a line that grew since the last
        request and has not stood still yet is not asked about now. The judge takes 0.5 to 1 s
        and the first audio waits JUDGE_HOLD_MS at most, so a request sent here could never be
        in time; it would only hold that audio and spend a request. The line is answered."""
        if self._settle is not None:
            self._cancel_settle()
            log.info("the line was still growing at the first audio; too late to judge, heard")

    def _maybe_judge(self, *, handed_over: bool) -> None:
        """Ask the addressee judge about the current line when it opens with one word and a
        comma that is not the assistant's name, names the assistant nowhere, the model asked
        for no work on it, and Dot is not speaking (words that come in while Dot speaks are
        Google's late transcript of the line being answered). First when it has
        JUDGE_AFTER_WORDS words after that word or the turn was handed over; again when it grew
        since (see JUDGE_ASKS_MAX). With Google's turn-taking a new piece only (re)starts the
        JUDGE_SETTLE_MS wait, and the line standing still counts as handed over."""
        if self._addressee is None or self._line_called_tool or self._speaking:
            return
        line = "".join(self._heard).strip()
        if not line or line == self._judged_line:
            return
        listening = self._copy.listening
        if addressee.opener(line, listening.names, listening.locale) is None:
            return
        if addressee.names_assistant(line, listening.names, listening.locale):
            self._cancel_settle()
            return
        if self._judge_asks >= JUDGE_ASKS_MAX:
            return
        if not self._own_turns and not handed_over:
            self._cancel_settle()  # the line is still growing: wait for it to stand still
            loop = asyncio.get_running_loop()
            self._settle = loop.call_later(JUDGE_SETTLE_MS / 1000, self._settled)
            return
        if self._judgement is None:
            if not handed_over and addressee.words_after_opener(line) < JUDGE_AFTER_WORDS:
                return
        elif not handed_over:
            return  # the user is still talking: asked again at the hand-over
        if self._judgement is not None:
            self._judgement.cancel()  # its verdict is on less of the line
        log.info(
            "addressee judge asked (%s, %d)",
            "at the hand-over" if handed_over else "mid-line",
            self._judge_asks + 1,
        )
        task = asyncio.create_task(self._judge(self._addressee, list(self._history), line))
        self._judgement, self._judged_line = task, line
        self._judge_asks += 1
        self._judging.add(task)
        task.add_done_callback(self._judging.discard)

    async def _judge(
        self, judge: AddresseeJudge, context: list[tuple[str, str]], line: str
    ) -> Verdict:
        began = time.monotonic()
        try:
            verdict = await judge.judge(context, line)
        except Exception as error:  # no verdict: the line is answered as if there were no judge
            verdict = Verdict(None, (time.monotonic() - began) * 1000, type(error).__name__)
        # the verdict and its time, never the user's words
        log.info(
            "addressee judge: %s in %.0f ms (%s)",
            verdict.to or "no verdict",
            verdict.ms,
            verdict.reason,
        )
        return verdict

    async def _judged_for_someone_else(self) -> bool:
        """At the answer's first audio: the judge said the line is for someone else. A verdict
        still out holds this audio at most JUDGE_HOLD_MS; none by then, or a work call on the
        line, and nothing is dropped. Nor is it when the verdict is on less than the whole line
        or the line names the assistant anywhere ("Emir, bir saniye bekle. Dot, saat kaç?")."""
        task = self._judgement
        if task is None or self._line_called_tool:
            return False
        line = "".join(self._heard).strip()
        listening = self._copy.listening
        if addressee.names_assistant(line, listening.names, listening.locale):
            log.info("the line names the assistant; no verdict drops its answer")
            return False
        if line != self._judged_line:
            log.info("the line grew after the judge was asked; it is heard")
            return False
        began = time.monotonic()
        verdict = await addressee.wait_briefly(task, JUDGE_HOLD_MS / 1000)
        held = (time.monotonic() - began) * 1000
        if verdict is None:
            log.info("the addressee judge was late (first audio held %.0f ms); it is heard", held)
            return False
        if held >= 1:
            log.info("first audio held %.0f ms for the addressee judge", held)
        return verdict.to == "other" and not self._line_called_tool

    def _suppress_reply(self) -> bool:
        """Respect explicit stops and side talk before the first audio packet.

        An opt-in name judge owns ambiguous name calls, including its timeout policy.
        The default path checks physical requests locally without waiting for a verdict.
        """
        if not self.QUIET_FOR_OTHERS or not self._heard or self._line_called_tool:
            return False
        line = "".join(self._heard)
        listening = self._copy.listening
        if self._addressee is None:
            return listening.stay_silent(line)
        return listening.requests_silence(line) or listening.calls_someone_else(line)

    def _drop(self, *, lifts_on_call: bool = False) -> None:
        """Drop the answer now coming, up to its end (or DROP_MAX_S with none of its audio)."""
        self._muted = self._drop_answer = True
        self._drop_lifts_on_call = lifts_on_call
        self._dropped_audio_at = time.monotonic()

    def _dot_audible(self) -> bool:
        """Dot is speaking, or the page still plays the end of what it said."""
        return self._speaking or time.monotonic() - self._page_busy_at < PAGE_BUSY_S

    def _user_talking(self) -> bool:
        """The user is speaking: a turn of ours is open, a voice under Dot's is being weighed,
        or the speech gate hears a voice."""
        return (
            self._turn_open
            or self._contest_ms is not None
            or (self._gate is not None and self._gate.open)
        )

    def note_played(self, message: dict[str, object]) -> None:
        """The page's playback report: whether Dot's voice still plays, and a dry spell (a
        break in Dot's voice) goes to the log."""
        if message.get("busy"):
            self._page_busy_at = time.monotonic()
        queued = message.get("queuedMs")
        if isinstance(queued, (int, float)):
            self._page_queued_ms = float(queued)
        dry = message.get("underruns")
        if isinstance(dry, int) and dry > self._underruns:
            self._underruns = dry
            log.info("playback ran dry (%d so far, cushion %s ms)", dry, message.get("cushionMs"))

    async def say(self, text: str) -> int:
        """A typed turn (tests and benchmarks)."""
        if self._ws is not None:
            await self._ws.send_str(json.dumps({"realtimeInput": {"text": text}}))
        return self._speech_id

    # --- Gemini side ---------------------------------------------------------------------

    async def _handle(self, data: dict[str, Any]) -> None:
        if self._turn_ended_at is not None and self._first_message_ms is None:
            self._first_message_ms = (time.monotonic() - self._turn_ended_at) * 1000
        if "toolCall" in data:
            for call in data["toolCall"].get("functionCalls", []):
                if self._hold_reply and self._turn_open:
                    # the answer to half a sentence asks for work: none starts on half a request.
                    # The model hears it was not started and calls again for the whole sentence.
                    log.info("a work call for half a sentence; not started")
                    self._stale_seen = True  # its audio is dropped with the rest of that answer
                    body = {"result": self._copy.work_too_soon}
                    await self._tool_response(call, self._session, body, scheduling="SILENT")
                    continue
                self._line_called_tool = True  # the line was for Dot after all: never dropped
                if self._drop_lifts_on_call:
                    log.info("a work call after the drop; the answer with it is heard")
                    self._muted = self._drop_answer = self._drop_lifts_on_call = False
                if any(not task.done() for task in self._calls.values()):
                    # The model asked again while Dot works (older models repeat a call after a
                    # status update): one task at a time, and no second "bakıyorum".
                    log.info("a second work call while one runs; answered silently")
                    body = {"result": self._copy.work_busy}
                    await self._tool_response(call, self._session, body, scheduling="SILENT")
                    continue
                task = asyncio.create_task(self._run_tool(call))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                call_id = str(call.get("id"))
                self._calls[call_id] = task
                task.add_done_callback(functools.partial(self._forget_call, call_id))
        if "toolCallCancellation" in data:
            # Google dropped the call (the user cut in and changed course): stop Dot's run too.
            for cancelled in data["toolCallCancellation"].get("ids", []):
                pending = self._calls.get(str(cancelled))
                if pending is not None:
                    log.info("Gemini cancelled a pending work call; it stops")
                    pending.cancel()
        update = data.get("sessionResumptionUpdate")
        if update and update.get("resumable") and update.get("newHandle"):
            self._resume = str(update["newHandle"])
        if "goAway" in data:
            log.info("Gemini Live will close the session soon; the next one resumes it")
        content = data.get("serverContent")
        if not content:
            return
        if content.get("interrupted"):
            await self._send_text(protocol.stop())  # first: the speaker must go quiet now
            log.info("Gemini heard the user cut in; the answer stops")
            self._muted = True
            # Google dropped it itself: the usual rules from here
            self._drop_answer = self._drop_lifts_on_call = False
            self._stale_seen = False
            if self._speaking:
                # the heard line holds only words that came in while Dot spoke (_begin_speech
                # closed the one before): Google's late transcript of the answered line. Closed
                # here, they never join the line the user cuts in with, nor mute its answer; a
                # turnComplete after this hits the muted return below, before the usual close
                await self._close_heard_line()
            await self._end_speech()
            return  # whatever audio rode along belongs to the answer that was cut
        heard = content.get("inputTranscription", {}).get("text")
        if heard:
            if not self._drop_answer:
                self._muted = False  # the user's new words: the next audio is a fresh answer
            self._heard.append(heard)
            await self._send_text(protocol.caption("user", "".join(self._heard), final=False))
            # with our own turns, a turn not open is one handed over: the whole line is in
            self._maybe_judge(handed_over=self._own_turns and not self._turn_open)
        # The answer being dropped ends with its turnComplete or generationComplete (no audio of
        # it follows either); if Google never says so, DROP_MAX_S with none of its audio lets the
        # next answer through. Counted from the last dropped audio, not the drop's start: a long
        # answer still streaming is never let through mid-sentence.
        ended = bool(content.get("turnComplete") or content.get("generationComplete"))
        now = time.monotonic()
        if self._drop_answer and now - self._dropped_audio_at > DROP_MAX_S:
            log.warning("a dropped answer never ended; the next audio is heard")
            self._muted = self._drop_answer = self._drop_lifts_on_call = False
        if self._drop_answer and content.get("modelTurn"):
            self._dropped_audio_at = now
        if self._muted:
            if ended:
                self._muted = self._drop_answer = self._drop_lifts_on_call = False
            return
        if self._hold_reply and self._turn_open:
            # an answer to the first half while the user still talks: never under their voice
            if content.get("modelTurn"):
                self._stale_seen = True
            if ended:
                self._stale_seen = False  # it ended here; the next answer is the whole one's
            return
        for part in content.get("modelTurn", {}).get("parts", []):
            inline = part.get("inlineData")
            if inline and str(inline.get("mimeType", "")).startswith("audio/pcm"):
                if not self._speaking and self._suppress_reply():
                    log.info("local listening rules suppressed the reply")
                    self._drop(lifts_on_call=True)
                    await self._close_heard_line()
                    return
                if not self._speaking:
                    self._skip_unsettled_line()  # too late to ask about the line as it stands
                if not self._speaking and await self._judged_for_someone_else():
                    log.info("the judge found the line for someone else; the answer is dropped")
                    self._drop(lifts_on_call=True)
                    await self._close_heard_line()
                    return
                await self._begin_speech()
                pcm = base64.b64decode(inline["data"])
                self._answer_ms += len(pcm) / 48  # 24 kHz, 16-bit
                await self._send_bytes(pcm)
        said = content.get("outputTranscription", {}).get("text")
        if said:
            self._said.append(said)
            self._said_at.append((self._answer_ms, said))
            await self._send_text(protocol.caption("agent", "".join(self._said), final=False))
        if self._heard and ((self._speaking and ended) or content.get("turnComplete")):
            # Dot chose silence (the words were for someone else), or the words came in while
            # Dot answered (Google's transcript of the answered line, late): close the user's
            # line so the next one starts afresh instead of piling onto it
            await self._close_heard_line()
        if ended:
            await self._end_speech()

    async def _begin_speech(self) -> None:
        if self._speaking:
            return
        if self._turn_ended_at is not None:
            gap = (time.monotonic() - self._turn_ended_at) * 1000
            log.info(
                "first audio %.0f ms after the turn was handed over (first message %.0f ms; "
                "the user's words in hand: %s)",
                gap,
                gap if self._first_message_ms is None else self._first_message_ms,
                "yes" if self._heard else "no",
            )
            self._turn_ended_at = None
        await self._close_heard_line()
        self._speaking = True
        self._said_at, self._answer_ms = [], 0.0
        self._speech_id += 1
        await self._send_text(protocol.state("speaking"))
        await self._send_text(protocol.speech("start", self._speech_id))

    async def _end_speech(self) -> None:
        if self._said:
            said = "".join(self._said)
            self._history.append(("assistant", said.strip()))
            await self._send_text(protocol.caption("agent", said, final=True))
            self._said = []
        if not self._speaking:
            return
        self._speaking = False
        self._forget_judgement()  # the answered line's; the next line is judged afresh
        await self._send_text(protocol.speech("end", self._speech_id))
        await self._send_text(protocol.state("listening"))

    def _forget_call(self, call_id: str, _: asyncio.Task[None]) -> None:
        self._calls.pop(call_id, None)

    async def _run_tool(self, call: dict[str, Any]) -> None:
        request = str(call.get("args", {}).get("request", ""))
        log.info("work called (%d characters)", len(request))  # never the user's words
        session = self._session
        loop = asyncio.get_running_loop()
        started = loop.time()
        news: list[str] = []  # Dot's newest status line, not told yet (the newest wins)

        async def on_status(text: str) -> None:
            if text.strip():
                news[:] = [text.strip()]

        await self._send_text(protocol.working(on=True))
        narrator = asyncio.create_task(self._narrate_work(call, session, request, news))
        try:
            if self._work is None:
                raise RuntimeError("no Dot is wired")
            answer = await self._work(request, on_status)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.warning("work failed: %s", type(error).__name__)
            answer = self._copy.work_failed
        finally:
            narrator.cancel()  # a line still waiting: the answer makes it stale
            with contextlib.suppress(Exception):
                await self._send_text(protocol.working(on=False))
        log.info("work answered after %.1f s", loop.time() - started)
        await self._tool_response(call, session, {"result": answer}, will_continue=False)

    async def _narrate_work(
        self, call: dict[str, Any], session: int, request: str, news: list[str]
    ) -> None:
        """While the host works: a progress line each time the call has been quiet long enough.

        Each is a real line (the request, Dot's own step, or a ``work_waiting`` line), never an
        empty placeholder: an empty willContinue response makes the model open a turn with
        nothing to say and call the tool again. Cancelled when the work answers."""
        loop = asyncio.get_running_loop()
        quiet_from = loop.time()  # the call itself: nothing said about it yet
        told = waited = 0
        unheard = 0  # lines sent since Dot was last heard: one retry, then wait for Dot
        waiting = self._copy.work_waiting
        while True:  # until the work answers: Dot's news may come late in a long task
            await asyncio.sleep(WORK_TICK_S)
            now = loop.time()
            if self._dot_audible():
                quiet_from, unheard = now, 0
                continue
            if self._user_talking():
                quiet_from = now  # never a line under the user's voice, nor right after it
                continue
            if unheard >= 2:
                continue  # the model has not spoken the line nor its retry: no pile-up
            quiet = now - quiet_from
            backoff = min(WORK_WAITING_S * 2**waited, WORK_WAITING_MAX_S)
            if quiet < (WORK_QUIET_S if unheard == 0 else backoff):
                continue
            if news:
                status = self._copy.work_status.format(status=news.pop())
            elif not told:
                status = self._copy.work_started.format(request=request[:120])
            elif waiting and waited < WORK_WAITING_LINES_MAX and quiet >= backoff:
                status = waiting[waited % len(waiting)]  # rotates: never the same twice in a row
                waited += 1
            else:
                continue
            told += 1
            unheard += 1
            log.info("progress line %d to the voice after %.1f s of quiet", told, quiet)
            await self._tool_response(call, session, {"status": status}, will_continue=True)
            await self._send_text(protocol.progress())  # the page holds its "hmm" for it
            quiet_from = loop.time()  # the model needs a moment to start on it

    async def _tool_response(
        self,
        call: dict[str, Any],
        session: int,
        body: dict[str, Any],
        *,
        will_continue: bool = False,
        scheduling: str = "WHEN_IDLE",
    ) -> None:
        # `scheduling` sits at the FunctionResponse's top level in Google's schema (Vertex
        # async function calling page, 2026-12-01); the Gemini API guide's examples put it in
        # `response`. Both, so either reading is met.
        response: dict[str, Any] = {
            "id": call.get("id"),
            "name": call.get("name", self._copy.tool_name),
            "response": {**body, "scheduling": scheduling},
            "scheduling": scheduling,
        }
        if will_continue:
            response["willContinue"] = True
        if session != self._session:  # the call id belongs to a session that is gone
            log.warning("dropped a Dot answer: its Gemini session was replaced")
            return
        if self._ws is not None and not self._ws.closed:
            await self._ws.send_str(json.dumps({"toolResponse": {"functionResponses": [response]}}))

    async def aclose(self) -> None:
        self._closed = True
        self._cancel_settle()
        tasks: list[asyncio.Task[Any]] = [
            *self._tasks,
            *self._judging,
            *([self._reader] if self._reader else []),
        ]
        for task in tasks:
            task.cancel()
        # Wait for them, so a Dot run in flight is cancelled on Dot's side too.
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.close()
        if self._http is not None:
            await self._http.close()
