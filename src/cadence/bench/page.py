"""A virtual page: plays the user into a voice server's WebSocket and listens like the browser.

It does what ``static/cadence-voice.js`` does with the server's messages, with a clock instead of
a sound card: it sends a 20 ms microphone frame every 20 ms (a line queued with ``speak``, else
silence), plays the agent's audio at real speed (20 ms per frame), pauses it when the server's
speech gate opens and resumes it on ``resume`` (or after the page's own fallback), drops it on
``stop``, and reports playback (``played``) as the page does. When the server asks for listening
sounds (``acks``) it plays one with the page's timing rule (simulated: the page's chance roll and
its word rules are left out, so it plays whenever one is due).

``heard`` (``heard.HeardPlayer``) replays the same events through the real page's playback
cushion and work murmur, read from its JavaScript: what the user would hear, simulated. It is
passive: the reports to the server stay those of the player above.

Everything is timed with ``time.perf_counter`` and kept for scoring; ``recording`` holds the mic
and the speaker side by side for the comparison video. No echo, no room: one clean voice.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

from .audio import (
    MIC_FRAME_BYTES,
    MIC_RATE,
    SPEAKER_FRAME_BYTES,
    SPEAKER_RATE,
    frame_rms,
    resample,
    write_wav,
)
from .heard import HeardPlayer, PageConstants, read_page_constants

FRAME_S = 0.02
TALKING_RMS = 0.015  # the page's floor for "the user is loud now"
ACK_AFTER_MS = 240  # cadence-voice.js: a listening sound after this much quiet
ACK_WINDOW_MS = 100
MIN_TURN_MS = 700
OWN_TURNS_RESUME_MS = 2500  # cadence-voice.js resumeMs(): the server decides, this is a net
GOOGLE_TURNS_RESUME_MS = 700
REPORT_EVERY = 5  # frames between playback reports (100 ms)


@dataclass
class SpokenLine:
    """A line queued on the microphone; its times fill in as its frames go out."""

    frames: int
    first_t: float | None = None
    last_t: float | None = None  # when its last frame went out: the user stopped
    sent: int = 0
    done: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class Tick:
    t: float
    source: str  # "agent", "ack" or "" (nothing playing)


class FakePage:
    def __init__(
        self,
        ws: Any,
        *,
        ack_clips: Callable[[str], list[bytes]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        murmur_clips: Callable[[str], list[bytes]] | None = None,
        page_constants: PageConstants | None = None,
    ) -> None:
        self.ws = ws
        self._ack_clips = ack_clips  # folder name -> 24 kHz clips (None: no listening sounds)
        self._murmur_clips = murmur_clips  # folder name -> its think sounds (None: no murmur)
        self.heard = HeardPlayer(page_constants or read_page_constants())
        self._clock = clock
        self.queue = bytearray()  # agent audio received and not yet played
        self.clip = bytearray()  # a listening sound playing (before the agent's audio)
        self.acks: list[bytes] = []
        self.held = False
        self.hold_until = 0.0
        self.own_turns = False
        self.gate_open = False
        self.working = False
        self.speech_id = 0
        self.played_ms = 0.0
        self.agent_played_ms = 0.0  # agent audio played since the session began
        self.ready = asyncio.Event()  # the server said "listening"
        self.events: list[tuple[float, str]] = []  # (time, kind): stop, held, resume, ...
        self.arrivals: list[tuple[float, int]] = []  # agent audio arriving: (time, bytes)
        self.ticks: list[Tick] = []
        self.captions: dict[str, str] = {"user": "", "agent": ""}
        self.mic_frames: list[bytes] = []
        self.speaker_frames: list[bytes] = []
        self.marks: dict[str, float] = {}
        self._mic: list[tuple[bytes, SpokenLine]] = []
        self._ack_index = 0
        self._spoke_from = 0.0
        self._last_loud = 0.0
        self._acked_this_turn = False
        self._tasks: list[asyncio.Task[None]] = []

    # --- driving -----------------------------------------------------------------------

    def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._read(), name="page-read"),
            asyncio.create_task(self._microphone(), name="page-mic"),
        ]

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await self.ws.close()

    def speak(self, pcm: bytes) -> SpokenLine:
        """Queue ``pcm`` on the microphone; await ``line.done`` for it to have gone out."""
        step = MIC_FRAME_BYTES
        chunks = [pcm[i : i + step].ljust(step, b"\0") for i in range(0, len(pcm), step)]
        line = SpokenLine(frames=len(chunks))
        if not chunks:
            line.done.set()
        self._mic.extend((chunk, line) for chunk in chunks)
        return line

    def mark(self, name: str) -> float:
        now = self._clock()
        self.marks[name] = now
        return now

    @property
    def playing(self) -> bool:
        return bool(self.clip) or (bool(self.queue) and not self.held)

    @property
    def queued_ms(self) -> float:
        return (len(self.queue) + len(self.clip)) / (SPEAKER_RATE * 2 / 1000)

    def first_event(self, kinds: tuple[str, ...], since: float) -> float | None:
        return next((t for t, kind in self.events if kind in kinds and t >= since), None)

    def first_arrival(self, since: float, until: float | None = None) -> float | None:
        return next(
            (t for t, _ in self.arrivals if t >= since and (until is None or t < until)), None
        )

    def first_sound(self, since: float) -> float | None:
        """The first time anything played (a listening sound or the agent) after ``since``."""
        return next((tick.t for tick in self.ticks if tick.t >= since and tick.source), None)

    def longest_silence_ms(self, start: float, end: float) -> float:
        """The longest stretch with nothing playing between ``start`` and ``end``."""
        longest = run = 0.0
        for tick in self.ticks:
            if tick.t < start or tick.t > end:
                continue
            run = 0.0 if tick.source else run + FRAME_S * 1000
            longest = max(longest, run)
        return longest

    def save_recording(self, path: Path) -> None:
        """Stereo 24 kHz WAV: left the microphone (the user, noises), right the speaker (the
        agent and the page's listening sounds), and ``<path>.json`` with the marks."""
        mic = np.frombuffer(b"".join(self.mic_frames), dtype=np.int16)
        speaker = np.frombuffer(b"".join(self.speaker_frames), dtype=np.int16)
        write_wav(path, [resample(mic, MIC_RATE, SPEAKER_RATE), speaker], SPEAKER_RATE)
        start = self.ticks[0].t if self.ticks else 0.0
        marks = {name: round(t - start, 3) for name, t in self.marks.items()}
        path.with_suffix(".json").write_text(json.dumps({"marks_s": marks}, indent=1))

    # --- the server's side -------------------------------------------------------------

    async def _read(self) -> None:
        async for message in self.ws:
            now = self._clock()
            if message.type == aiohttp.WSMsgType.BINARY:
                self.queue.extend(message.data)
                self.arrivals.append((now, len(message.data)))
                self.heard.audio(message.data, now)
            elif message.type == aiohttp.WSMsgType.TEXT:
                self.on_message(json.loads(message.data), now)
            else:
                break

    def on_message(self, data: dict[str, Any], now: float) -> None:
        kind = data.get("type")
        if kind == "state" and data.get("state") == "listening":
            self.ready.set()
        elif kind == "acks" and self._ack_clips is not None:
            self.acks = self._ack_clips(str(data.get("folder", "default")))
            if self._murmur_clips is not None:
                self.heard.murmurs = self._murmur_clips(str(data.get("folder", "default")))
        elif kind == "turns":
            self.own_turns = bool(data.get("own"))
        elif kind == "gate":
            self._on_gate(bool(data.get("open")), now)
        elif kind == "resume":
            self.held = False
            self.events.append((now, "resume"))
        elif kind == "stop":
            self.held = False
            self.queue.clear()
            self.clip.clear()
            self.heard.stop()
            self.events.append((now, "stop"))
        elif kind == "speech" and data.get("phase") == "start":
            self.speech_id = int(data.get("id", 0))
            self.played_ms = 0.0
            self._acked_this_turn = False
            self._spoke_from = 0.0
        elif kind == "working":
            self.working = bool(data.get("on"))
            self.heard.set_working(self.working)
            self.events.append((now, "working_on" if self.working else "working_off"))
        elif kind == "progress":
            self.heard.progress(now)
            self.events.append((now, "progress"))
        elif kind == "caption":
            self.captions[str(data.get("who"))] = str(data.get("text", ""))

    def _resume_ms(self) -> int:
        return OWN_TURNS_RESUME_MS if self.own_turns else GOOGLE_TURNS_RESUME_MS

    def _on_gate(self, is_open: bool, now: float) -> None:
        self.gate_open = is_open
        if not is_open:
            return
        self.heard.gate_opened()
        if self.clip and not self.queue:  # our own listening sound alone: just drop it
            self.clip.clear()
            return
        if self.queue and not self.held:
            self.held = True
            self.events.append((now, "held"))
        if self.held:
            self.hold_until = now + self._resume_ms() / 1000

    # --- the clock: microphone out, speaker on ----------------------------------------

    async def _microphone(self) -> None:
        deadline = self._clock()
        frames = 0
        while True:
            now = self._clock()
            frame, line = self._mic.pop(0) if self._mic else (bytes(MIC_FRAME_BYTES), None)
            await self.ws.send_bytes(frame)
            self.mic_frames.append(frame)
            if line is not None:
                if line.first_t is None:
                    line.first_t = now
                line.sent += 1
                if line.sent == line.frames:
                    line.last_t = now
                    line.done.set()
            self.tick(frame, now)
            frames += 1
            if frames % REPORT_EVERY == 0:
                await self.ws.send_str(json.dumps(self.report()))
            deadline += FRAME_S
            await asyncio.sleep(max(0.0, deadline - self._clock()))

    def tick(self, frame: bytes, now: float) -> None:
        """One 20 ms step of the page: the hold timer, a listening sound, the speaker."""
        levels = frame_rms(frame)
        loud = bool(len(levels)) and float(levels[0]) >= TALKING_RMS
        if self.held and self.gate_open and loud:
            self.hold_until = now + self._resume_ms() / 1000
        if self.held and now >= self.hold_until:
            self.held = False
            self.events.append((now, "fallback_resume"))
        self._maybe_ack(loud and self.gate_open, now)
        source, chunk = "", b""
        if self.clip:
            source, chunk = "ack", bytes(self.clip[:SPEAKER_FRAME_BYTES])
            del self.clip[:SPEAKER_FRAME_BYTES]
        elif self.queue and not self.held:
            source, chunk = "agent", bytes(self.queue[:SPEAKER_FRAME_BYTES])
            del self.queue[:SPEAKER_FRAME_BYTES]
            ms = len(chunk) / (SPEAKER_RATE * 2 / 1000)
            self.played_ms += ms
            self.agent_played_ms += ms
        self.ticks.append(Tick(now, source))
        self.heard.tick(now, held=self.held, gate_open=self.gate_open)
        self.speaker_frames.append(chunk.ljust(SPEAKER_FRAME_BYTES, b"\0"))

    def _maybe_ack(self, loud_now: bool, now: float) -> None:
        """cadence-voice.js maybeAck, without the chance roll and the word rules."""
        if loud_now:
            if not self._spoke_from or now - self._last_loud > 1.5:
                self._spoke_from = now
            self._last_loud = now
            return
        if not self.acks or self._acked_this_turn or not self._spoke_from or self.held:
            return
        quiet_ms = (now - self._last_loud) * 1000
        if not ACK_AFTER_MS <= quiet_ms <= ACK_AFTER_MS + ACK_WINDOW_MS:
            return
        if (self._last_loud - self._spoke_from) * 1000 < MIN_TURN_MS or self.playing:
            return
        last_audio = self.arrivals[-1][0] if self.arrivals else -1e9
        if now - last_audio < 0.5:
            return
        self._acked_this_turn = True
        clip = self.acks[self._ack_index % len(self.acks)]
        self.clip.extend(clip)
        self.heard.audio(clip, now, source="ack")
        self._ack_index += 1
        self.events.append((now, "ack"))

    def report(self) -> dict[str, Any]:
        return {
            "type": "played",
            "id": self.speech_id,
            "ms": round(self.played_ms),
            "busy": self.playing,
            "queuedMs": round(self.queued_ms),
        }


def load_ack_clips(folder: str, kind: str | None = None) -> list[bytes]:
    """The page's listening sounds of ``folder`` (``static/acks/<folder>``), 24 kHz PCM; of
    one ``kind`` only when given ("think": the murmur's)."""
    from ..local.server import STATIC

    base = STATIC / "acks" / folder
    index = base / "index.json"
    if not index.is_file():
        return []
    entries = json.loads(index.read_text(encoding="utf-8"))
    return [
        (base / str(entry["file"])).read_bytes()
        for entry in entries
        if kind is None or entry.get("kind") == kind
    ]


def load_think_clips(folder: str) -> list[bytes]:
    """The think sounds ("hmm") the page's work murmur picks from."""
    return load_ack_clips(folder, "think")
