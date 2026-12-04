"""What the user would hear on the real page, simulated: its playback cushion and its work murmur.

The fake page (``page.FakePage``) plays the agent's audio the moment it arrives, which is what
the bench measures at the WebSocket. The real page does two things more:

- ``static/worklets.js`` (SpeakerPlayer) waits for a cushion before it plays: ``cushion``
  samples queued, or as long as that much audio would last, after the queue was empty. A dry
  spell mid-answer (new audio within ``dry_window_s`` of running dry) grows the cushion.
- ``static/cadence-voice.js`` (maybeWorkMurmur) plays a think sound ("hmm") in the answering
  voice when a task runs and nothing has played for ``WORK_QUIET_MS``, at most ``WORK_MURMURS``
  per task, ``WORK_MURMUR_GAP_MS`` apart, and none within ``PROGRESS_HOLD_MS`` of the server's
  ``progress`` message (a progress line the model is about to speak).

``HeardPlayer`` replays both on the fake page's own events (audio in, gate, hold, stop,
listening sounds, the task's start and end), with the constants read from those two files
(:func:`read_page_constants`), so the simulation cannot drift from the page. It is passive: the
fake page's reports to the server stay those of the unsimulated player.

Left out, so these numbers are simulated, not measured: the browser's audio clock (the
worklet runs every 2.7 ms, this every 20 ms), the 5 ms fades, the step back on ``resume``, and
the chance in ``pickAck`` (the think sounds are taken in turn instead).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .audio import SPEAKER_FRAME_BYTES, SPEAKER_RATE

FRAME_S = 0.02


@dataclass(frozen=True, slots=True)
class PageConstants:
    work_quiet_ms: int
    work_murmur_gap_ms: int
    work_murmurs: int
    progress_hold_ms: int
    cushion: int  # 24 kHz samples
    cushion_grow: int
    cushion_max: int
    dry_window_s: float


def _static() -> Path:
    from ..local.server import STATIC

    return STATIC


def _find(pattern: str, text: str, where: str) -> re.Match[str]:
    match = re.search(pattern, text)
    if match is None:
        raise ValueError(f"{where}: the simulation's constant is gone ({pattern})")
    return match


def read_page_constants(static: Path | None = None) -> PageConstants:
    """The page's own numbers, read from its JavaScript."""
    folder = static or _static()
    page = (folder / "cadence-voice.js").read_text(encoding="utf-8")
    worklet = (folder / "worklets.js").read_text(encoding="utf-8")
    murmur = _find(
        r"const WORK_QUIET_MS = (\d+), WORK_MURMUR_GAP_MS = (\d+), WORK_MURMURS = (\d+);",
        page,
        "cadence-voice.js",
    )
    hold = _find(r"const PROGRESS_HOLD_MS = (\d+);", page, "cadence-voice.js")
    cushion = _find(r"this\.cushion = (\d+);", worklet, "worklets.js")
    grow = _find(
        r"currentTime - this\.dryAt < ([\d.]+)\) \{\s*this\.underruns \+= 1;\s*"
        r"this\.cushion = Math\.min\((\d+), this\.cushion \+ (\d+)\);",
        worklet,
        "worklets.js",
    )
    return PageConstants(
        work_quiet_ms=int(murmur.group(1)),
        work_murmur_gap_ms=int(murmur.group(2)),
        work_murmurs=int(murmur.group(3)),
        progress_hold_ms=int(hold.group(1)),
        cushion=int(cushion.group(1)),
        cushion_grow=int(grow.group(3)),
        cushion_max=int(grow.group(2)),
        dry_window_s=float(grow.group(1)),
    )


@dataclass
class Segment:
    source: str  # "agent", "ack" (a listening sound) or "murmur"
    pcm: bytearray


@dataclass
class HeardPlayer:
    constants: PageConstants
    murmurs: list[bytes] = field(default_factory=list)  # the voice's think sounds, in turn
    queue: list[Segment] = field(default_factory=list)
    ticks: list[tuple[float, str]] = field(default_factory=list)  # (time, source or "")
    cushion: int = 0
    playing: bool = False
    waiting_since: float = 0.0
    dry_at: float = -1.0
    underruns: int = 0
    working: bool = False
    murmured: int = 0  # murmurs this task
    murmur_index: int = 0
    last_murmur_at: float = -1e9  # (the page's 0 is its load time: long before a task)
    last_progress_at: float = -1e9  # the server's last `progress` message
    last_audio_at: float = -1e9
    last_play_at: float = -1e9
    murmur_times: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cushion = self.constants.cushion

    @property
    def queued_samples(self) -> int:
        return sum(len(segment.pcm) for segment in self.queue) // 2

    @property
    def busy(self) -> bool:
        return self.playing or bool(self.queue)

    # --- the page's events --------------------------------------------------------------

    def audio(self, pcm: bytes, now: float, source: str = "agent") -> None:
        """Audio handed to the worklet (the agent's, or one of the page's own clips)."""
        if not pcm:
            return
        if source == "agent":
            self.last_audio_at = now
        if not self.queue and not self.playing:
            self.waiting_since = now
            if self.dry_at >= 0 and now - self.dry_at < self.constants.dry_window_s:
                self.underruns += 1
                grown = self.cushion + self.constants.cushion_grow
                self.cushion = min(self.constants.cushion_max, grown)
            self.dry_at = -1.0
        if self.queue and self.queue[-1].source == source:
            self.queue[-1].pcm.extend(pcm)
        else:
            self.queue.append(Segment(source, bytearray(pcm)))

    def stop(self) -> None:
        self.queue.clear()
        self.playing = False
        self.dry_at = -1.0

    def gate_opened(self) -> None:
        """The page drops its own clip when it alone plays (cadence-voice.js onGate)."""
        if self.queue and all(segment.source != "agent" for segment in self.queue):
            self.stop()

    def set_working(self, on: bool) -> None:
        self.working = on
        if on:
            self.murmured = 0
            self.last_murmur_at = -1e9

    def progress(self, now: float) -> None:
        """The server sent a progress line to the model (``progress``)."""
        self.last_progress_at = now

    # --- the clock ------------------------------------------------------------------------

    def tick(self, now: float, *, held: bool, gate_open: bool) -> None:
        """20 ms: maybe a murmur, then the worklet's start rule, then one frame played."""
        self._maybe_murmur(now, gate_open)
        queued = self.queued_samples
        if (
            not self.playing
            and queued
            and (queued >= self.cushion or now - self.waiting_since >= self.cushion / SPEAKER_RATE)
        ):
            self.playing = True
        source = ""
        if self.playing and not held and self.queue:
            want = SPEAKER_FRAME_BYTES
            while want and self.queue:
                head = self.queue[0]
                source = source or head.source
                taken = min(want, len(head.pcm))
                del head.pcm[:taken]
                want -= taken
                if not head.pcm:
                    self.queue.pop(0)
            self.last_play_at = now
            if not self.queue:  # ran dry: wait for a cushion before going on
                self.playing = False
                self.dry_at = now
        self.ticks.append((now, source))

    def _maybe_murmur(self, now: float, gate_open: bool) -> None:
        c = self.constants
        if not self.working or self.busy or gate_open or not self.murmurs:
            return
        if self.murmured >= c.work_murmurs:
            return
        quiet_ms = (now - max(self.last_audio_at, self.last_play_at)) * 1000
        if quiet_ms < c.work_quiet_ms or (now - self.last_murmur_at) * 1000 < c.work_murmur_gap_ms:
            return
        if (now - self.last_progress_at) * 1000 < c.progress_hold_ms:
            return  # the model's own line is on its way
        clip = self.murmurs[self.murmur_index % len(self.murmurs)]
        self.murmur_index += 1  # the next one is another sound
        self.murmured += 1
        self.last_murmur_at = now
        self.murmur_times.append(now)
        self.audio(clip, now, source="murmur")

    # --- what was heard -------------------------------------------------------------------

    def first_sound(self, since: float, sources: tuple[str, ...] = ()) -> float | None:
        """The first frame played at or after ``since`` (of ``sources`` only, when given)."""
        return next(
            (
                t
                for t, source in self.ticks
                if t >= since and source and (not sources or source in sources)
            ),
            None,
        )

    def longest_silence_ms(self, start: float, end: float) -> float:
        longest = run = 0.0
        for t, source in self.ticks:
            if t < start or t > end:
                continue
            run = 0.0 if source else run + FRAME_S * 1000
            longest = max(longest, run)
        return longest
