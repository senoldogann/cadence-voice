"""One spoken conversation over one connection: hears, speaks, and gives way when interrupted.

The session owns the four things that have to be fast and exact:

* **what is being said right now.** Speech is sent faster than it plays, so the session tracks
  when the client's speaker is expected to finish (``playing``), not when the synthesis ended;
* **giving way.** A plain session stops on confirmed speech. A dictated session holds the
  queue until the transcript determines whether to resume it or discard it.
* **what the user heard.** On an interruption it keeps how many seconds of the speech were
  played and which words that is, so the conversation can say where it was cut;
* **where the speech ends.** Digital silence from the synthesizer is a pause between pieces. It
  is sent only when sound follows it, so the agent stops being audible with its last word. A
  voice over the last ``_CLOSING_S`` of a finished answer is a reply to it, the way people start
  to answer over the end of a question: the answer plays out and the voice is an ordinary turn.

Judgment (when to say "hı hı", when to take the floor) stays in the pure Cadence core; this
module only connects audio, the detector and the engines.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from . import protocol
from .engines import TextToSpeech
from .vad import WINDOW_S, WINDOW_SAMPLES, SpeechDetector, VadEvent

log = logging.getLogger("cadence.local")

SendBytes = Callable[[bytes], Awaitable[None]]
SendText = Callable[[str], Awaitable[None]]

_BYTES_PER_SECOND = protocol.SPEAKER_RATE * 2
_CONFIDENT_SPEECH = 0.9
_EARLY_HOLD_S = 3 * WINDOW_S
_UNCERTAIN_SPEECH_S = 7 * WINDOW_S
#: Turns overlap by up to about half a second in conversation: the last word of a question.
_CLOSING_S = 0.6


@dataclass(frozen=True, slots=True)
class Interruption:
    """The agent was cut off: which speech, how long the user heard it, and which words."""

    speech_id: int
    heard_s: float
    total_s: float  # audio that had been sent for it when it was cut
    spoken_text: str = ""  # the words that had been played (the rest was never heard)


async def _one(text: str) -> AsyncIterator[str]:
    yield text


class Session:
    def __init__(
        self,
        send_bytes: SendBytes,
        send_text: SendText,
        *,
        detector: SpeechDetector,
        synth: TextToSpeech,
        clock: Callable[[], float] = time.monotonic,
        on_vad: Callable[[VadEvent], None] | None = None,
        on_interruption: Callable[[Interruption], None] | None = None,
        barge_in_confirm_s: float = 0.0,
    ) -> None:
        self._send_bytes = send_bytes
        self._send_text = send_text
        self._detector = detector
        self._synth = synth
        self._clock = clock
        self._on_vad = on_vad
        self._on_interruption = on_interruption
        self._speech_id = 0
        self._task: asyncio.Task[None] | None = None
        # When the client's playback queue runs dry. Clips and speech share one queue.
        self._free_at = 0.0
        self._paused_at: float | None = None
        self._playback_ready = asyncio.Event()
        self._playback_ready.set()
        self._held_s = 0.0
        self._waiting = False
        # The speech now playing: (start, seconds) of every chunk, and (text, seconds) per piece.
        self._chunks: list[tuple[float, float]] = []
        self._pieces: list[tuple[str, float]] = []
        self._closed = False
        # Speech that starts while the agent is audible is only a *suspect* until it has lasted
        # ``barge_in_confirm_s``: the agent's own voice leaking back into the microphone, a
        # cough or a click is gone by then and must not cut the agent off. Nothing of a suspect
        # segment reaches ``on_vad`` unless it is confirmed.
        self._confirm_s = barge_in_confirm_s
        self._suspect: VadEvent | None = None

    # --- what is playing --------------------------------------------------------------------

    def _playback_time(self) -> float:
        """Only playback time counts toward the words the user has heard."""
        now = self._clock() if self._paused_at is None else self._paused_at
        return now - self._held_s

    @property
    def held(self) -> bool:
        return self._paused_at is not None

    @property
    def waiting(self) -> bool:
        """The user asked to keep this answer paused across turns."""
        return self._waiting

    async def wait_for_user(self) -> None:
        if self.held and not self._waiting:
            self._waiting = True
            await self._send_text(protocol.pause())

    async def resume(self) -> None:
        if self._paused_at is None:
            return
        self._waiting = False
        self._held_s += self._clock() - self._paused_at
        self._paused_at = None
        await self._send_text(protocol.resume())
        await self._send_text(protocol.gate(is_open=False))
        self._playback_ready.set()

    async def _yield_floor(self) -> None:
        await self.interrupt()

    @property
    def playing(self) -> bool:
        """The client's speaker is expected to still be playing the agent's speech."""
        return bool(self._chunks) and self._playback_time() < self._free_at

    @property
    def closing(self) -> bool:
        """The whole answer has been sent and only its last moment is left to play."""
        sent = self._task is None or self._task.done()
        left_s = self._free_at - self._playback_time()
        return sent and self.playing and not self.held and left_s <= _CLOSING_S

    @property
    def sent_s(self) -> float:
        return sum(seconds for _, seconds in self._chunks)

    def heard_s(self) -> float:
        """Seconds of the current speech the speaker has played by now."""
        now = self._playback_time()
        return sum(min(max(now - start, 0.0), seconds) for start, seconds in self._chunks)

    def spoken_text(self) -> str:
        """The words of the current speech that have been played, cut at a word."""
        heard = self.heard_s()
        words: list[str] = []
        for text, seconds in self._pieces:
            tokens = text.split()
            if heard >= seconds - 1e-6:
                words.extend(tokens)
                heard -= seconds
                continue
            if seconds > 0:
                words.extend(tokens[: int(len(tokens) * heard / seconds)])
            break
        return " ".join(words)

    # --- hearing ----------------------------------------------------------------------------

    @property
    def _audible(self) -> bool:
        return self._playback_time() < self._free_at  # speech or a clip is still playing

    async def feed_mic(self, pcm: bytes) -> None:
        """Microphone audio from the client. Speech while the agent is playing interrupts it."""
        if self._closed:
            return
        # A long packet may contain both the interruption and its trailing silence.
        # Evaluate each detector window exactly as for small microphone frames.
        step = WINDOW_SAMPLES * 2
        for offset in range(0, len(pcm), step):
            await self._hear_window(pcm[offset : offset + step])

    async def _hear_window(self, pcm: bytes) -> None:
        for event in self._detector.push(pcm):
            await self._on_event(event)
        suspect = self._suspect
        if suspect is not None:
            if not self._detector.continuous_speech_s:
                return
            if not self._audible:  # the agent stopped by itself: this is an ordinary turn
                self._suspect = None
                self._deliver(suspect)
            elif self._confirmed():
                self._suspect = None
                heard_ms = round(self._detector.continuous_speech_s * 1000)
                if self.closing:
                    log.info("speech over the end of the answer", extra={"speech_ms": heard_ms})
                else:
                    log.info("barge-in confirmed", extra={"speech_ms": heard_ms})
                    await self._yield_floor()
                self._deliver(suspect)

    def _confirmed(self) -> bool:
        return self._detector.continuous_speech_s >= self._confirm_s

    async def _on_event(self, event: VadEvent) -> None:
        if event.kind == "start" and self._audible and not self.waiting:
            if self._confirm_s <= 0:
                if not self.closing:
                    await self._yield_floor()
                self._deliver(event)
            else:
                self._suspect = event  # decided in ``feed_mic`` once it has lasted long enough
            return
        if self._suspect is not None:
            if event.kind == "end":
                log.info(
                    "ignored %.0f ms of speech while the agent was talking",
                    (event.at_s - self._suspect.at_s) * 1000,
                )
                self._suspect = None
            return  # a pause or resume inside a suspect segment: still undecided
        self._deliver(event)

    def _deliver(self, event: VadEvent) -> None:
        if self._on_vad is not None:
            self._on_vad(event)

    # --- speaking ---------------------------------------------------------------------------

    async def send(self, message: str) -> None:
        """A control message to the client (state, caption)."""
        await self._send_text(message)

    async def say(self, text: str) -> int:
        """Speak ``text``, replacing whatever is playing. Returns the speech id."""
        return await self.speak(_one(text))

    async def speak(self, pieces: AsyncIterator[str]) -> int:
        """Speak the pieces one after another, each as soon as it exists, replacing whatever is
        playing. The last moment of a finished answer is not cut: the new speech follows it.
        Returns the speech id."""
        if not self.closing:
            await self.interrupt(report=False, clips=False)
        self._speech_id += 1
        speech_id = self._speech_id
        self._chunks, self._pieces = [], []
        self._task = asyncio.create_task(self._speak(speech_id, pieces), name=f"speech-{speech_id}")
        return speech_id

    async def play_clip(self, pcm: bytes) -> None:
        """Queue a short pre-rendered sound (a "hı hı"). It is not speech: it does not count as
        the agent talking, so the user speaking over it interrupts nothing."""
        if self._closed or not pcm:
            return
        self._enqueue_time(len(pcm) / _BYTES_PER_SECOND)
        await self._send_bytes(pcm)

    def _enqueue_time(self, seconds: float) -> float:
        start = max(self._playback_time(), self._free_at)
        self._free_at = start + seconds
        return start

    async def _speak(self, speech_id: int, pieces: AsyncIterator[str]) -> None:
        started = False
        pause = b""  # digital silence, held back until sound follows it
        try:
            async for text in pieces:
                piece_s = 0.0
                await self._playback_ready.wait()
                async for chunk in self._synth.synthesize(text):
                    await self._playback_ready.wait()
                    if not chunk.strip(b"\0"):
                        pause += chunk
                        continue
                    if not started:
                        # A draft can disappear without ever reaching the speaker.
                        await self._send_text(protocol.state("speaking"))
                        await self._send_text(protocol.speech("start", speech_id))
                        started = True
                    elif pause:
                        pause_s = len(pause) / _BYTES_PER_SECOND
                        self._chunks.append((self._enqueue_time(pause_s), pause_s))
                        if piece_s:
                            piece_s += pause_s  # inside this piece
                        else:
                            self._pieces.append(("", pause_s))  # between two pieces: no words
                        await self._send_bytes(pause)
                    pause = b""
                    seconds = len(chunk) / _BYTES_PER_SECOND
                    self._chunks.append((self._enqueue_time(seconds), seconds))
                    piece_s += seconds
                    await self._send_bytes(chunk)
                await self._playback_ready.wait()
                self._pieces.append((text, piece_s))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("speech synthesis failed")
        finally:
            aclose = getattr(pieces, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
        if started:
            await self._send_text(protocol.speech("end", speech_id))

    async def interrupt(self, *, report: bool = True, clips: bool = True) -> Interruption | None:
        """Stop the speech at once. Returns what was cut, or ``None`` if no speech was playing.

        ``clips`` also stops a pre-rendered sound that is still playing (the user spoke up);
        a new speech passes ``False`` so that it does not cut the "hmm" in front of it."""
        was_playing = self.playing
        was_audible = was_playing or (clips and self._playback_time() < self._free_at)
        cut: Interruption | None = None
        if was_playing:
            cut = Interruption(self._speech_id, self.heard_s(), self.sent_s, self.spoken_text())
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        if was_audible:
            await self._send_text(protocol.stop())  # before anything else: it is the urgent part
            self._free_at = 0.0  # the client dropped its queue, clips included
            if self.held:
                self._waiting = False
                self._paused_at = None
                self._playback_ready.set()
                await self._send_text(protocol.gate(is_open=False))
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._chunks, self._pieces = [], []
        if cut is not None and report and self._on_interruption is not None:
            self._on_interruption(cut)
        return cut

    async def aclose(self) -> None:
        self._closed = True
        # The client is usually gone already: telling it to stop is not worth an error.
        with contextlib.suppress(Exception):
            await self.interrupt(report=False)


class DictatedSession(Session):
    """Keep the queue while local dictation distinguishes agreement from a new turn."""

    def _confirmed(self) -> bool:
        # A soft voice can still interrupt. Brief, low-confidence coughs and knocks cannot.
        return super()._confirmed() and (
            self._detector.speech_peak >= _CONFIDENT_SPEECH
            or self._detector.continuous_speech_s >= _UNCERTAIN_SPEECH_S
        )

    async def _hear_window(self, pcm: bytes) -> None:
        """Briefly hold playback after three voiced windows. A blip releases it immediately."""
        await super()._hear_window(pcm)
        if self._suspect is None:
            return
        if not self._detector.continuous_speech_s and self.held:
            await self.resume()
        elif (
            self._detector.continuous_speech_s >= _EARLY_HOLD_S
            and self._detector.speech_peak >= _CONFIDENT_SPEECH
            and self.playing
            and not self.closing
        ):
            await self._yield_floor()

    async def _yield_floor(self) -> None:
        if not self.playing:  # an opener or listening clip alone has nothing to resume
            await self.interrupt()
        elif not self.held:
            self._paused_at = self._clock()
            self._playback_ready.clear()
            await self._send_text(protocol.gate(is_open=True))
