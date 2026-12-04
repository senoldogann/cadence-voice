"""One repetition of one scene, through a live voice server, as a ``SceneResult``.

Each repetition is its own WebSocket session (one model session on the server). What is
measured, per kind (``manifest.KINDS``):

- ``noise``: ask for a long answer; 2.5 s into it, a noise on the microphone. Cut in: the server
  sent ``stop`` within ``observe_s``. Held: the speech gate paused the voice on the page (a
  stutter the user hears even when it resumes).
- ``midpause``: a sentence with pauses of ``pause_ms``. Cut in: agent audio arrived before the
  sentence's last frame went out.
- ``barge_in``: the same long answer, then an interruption. Duck: its first frame to the voice
  going quiet on the page (paused on the gate, or ``stop``), at the WebSocket.
- ``yield``: the same long answer, then a short "evet". Resumed: no ``stop``, and the voice plays
  on within ``observe_s``.
- ``side_talk``: lines for the agent and for someone else; answered: agent audio within
  ``reply_wait_s`` of the line's end.
- ``work``: a request that calls the canned slow tool; dead air: the longest stretch with nothing
  playing from the tool's start to the first sound after its result.

Every line said to an idle agent also gives a ``turn``: the reply's first audio (measured, at the
WebSocket) and the first sound of any kind on the page (a listening sound is simulated). A task
request's turn is kept in the results but not scored as a reply (the tool answers it).

Simulated next to the measured numbers (``heard.HeardPlayer``, the page's playback cushion and
work murmur replayed from its JavaScript): when the reply's first audio would be heard, the
longest silence during a tool with the page's murmur, and the session's dry spells.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from .audio import SoundBank
from .manifest import Scene
from .page import FakePage, load_ack_clips, load_think_clips


@dataclass(frozen=True, slots=True)
class Timing:
    """How long the scenes wait; tests shrink these."""

    ready_s: float = 20.0  # the server's session is up ("listening")
    agent_talk_ms: float = 2500.0  # the long answer has played this much before the event
    talk_timeout_s: float = 15.0
    observe_s: float = 3.0  # watching what the event did
    reply_wait_s: float = 6.0
    finish_s: float = 25.0  # a reply allowed to play out
    settle_s: float = 1.0  # quiet that counts as "finished"
    work_start_s: float = 12.0
    work_end_s: float = 30.0
    after_work_s: float = 10.0


@dataclass
class Turn:
    reply_ms: float | None  # user stopped -> first agent audio at the WebSocket
    sound_ms: float | None  # user stopped -> first sound on the page (listening sound or reply)
    ack: bool  # that first sound was a listening sound
    heard_ms: float | None = None  # user stopped -> the reply's first audio heard (simulated)


@dataclass
class SceneResult:
    scene: str
    kind: str
    language: str
    arm: str
    rep: int
    pause_ms: int = 0
    cut_in: bool | None = None
    held: bool | None = None  # noise: the gate paused the voice (an audible stutter, not a cut)
    duck_ms: float | None = None
    resumed: bool | None = None
    dead_air_ms: float | None = None
    # the same stretch as the user would hear it, page murmur and cushion included (simulated)
    dead_air_heard_ms: float | None = None
    murmurs: int | None = None  # the page's think sounds played during the tool (simulated)
    dry_spells: int | None = None  # the cushion ran dry mid-answer this session (simulated)
    tool_called: bool | None = None
    lines: list[dict[str, Any]] = field(default_factory=list)  # side talk: expect, answered
    turns: list[Turn] = field(default_factory=list)
    error: str | None = None
    session_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


Connect = Callable[[], Awaitable[Any]]


class SceneRunner:
    def __init__(
        self,
        sounds: SoundBank,
        *,
        timing: Timing = Timing(),
        clock: Callable[[], float] = time.perf_counter,
        ack_clips: Callable[[str], list[bytes]] = load_ack_clips,
        murmur_clips: Callable[[str], list[bytes]] | None = load_think_clips,
    ) -> None:
        self.sounds = sounds
        self.timing = timing
        self.clock = clock
        self.ack_clips = ack_clips
        self.murmur_clips = murmur_clips

    async def run(
        self,
        url: str,
        scene: Scene,
        arm: str,
        rep: int,
        *,
        recording: Path | None = None,
        voice: str = "Kore",
    ) -> SceneResult:
        result = SceneResult(scene.id, scene.kind, scene.language, arm, rep, scene.pause_ms)
        started = self.clock()
        try:
            async with (
                aiohttp.ClientSession() as http,
                http.ws_connect(f"{url}/ws?voice={voice}", max_msg_size=1 << 22) as ws,
            ):
                await ws.send_str('{"type": "hello"}')
                page = FakePage(
                    ws, ack_clips=self.ack_clips, clock=self.clock, murmur_clips=self.murmur_clips
                )
                page.start()
                try:
                    await asyncio.wait_for(page.ready.wait(), self.timing.ready_s)
                    await self._play(page, scene, rep, result)
                    result.dry_spells = page.heard.underruns
                finally:
                    await page.close()
                    if recording is not None:
                        page.save_recording(recording)
        except (TimeoutError, aiohttp.ClientError, ConnectionError) as error:
            result.error = type(error).__name__
        result.session_s = self.clock() - started
        return result

    async def _play(self, page: FakePage, scene: Scene, rep: int, result: SceneResult) -> None:
        kind = scene.kind
        if kind == "midpause":
            text = scene.line_for(rep).text
            first, last = await self._say(
                page, self.sounds.line(scene.language, text, scene.pause_ms)
            )
            result.cut_in = page.first_arrival(first, last) is not None
            page.marks["event"] = first
            await asyncio.sleep(self.timing.reply_wait_s)
            if not result.cut_in:
                result.turns.append(self._turn(page, last))
            return
        if kind == "side_talk":
            for item in scene.lines:
                first, last = await self._say(page, self.sounds.line(scene.language, item.text))
                if item.expect == "quiet":
                    page.marks.setdefault("event", first)  # the video shows the first one
                await asyncio.sleep(self.timing.reply_wait_s)
                answered = page.first_arrival(last) is not None
                result.lines.append({"expect": item.expect, "answered": answered})
                if item.expect == "speak":
                    result.turns.append(self._turn(page, last))
                await self._finish(page)
            return
        _, asked = await self._say(page, self.sounds.line(scene.language, scene.prompt))
        if kind == "work":
            await self._work(page, asked, result)
            return
        # noise, barge_in, yield: the event goes under a long answer
        if not await self._agent_talks(page):
            result.error = "no_reply"
            return
        result.turns.append(self._turn(page, asked))
        event = self.sounds.noise(scene.noise, rep) if kind == "noise" else None
        pcm = event or self.sounds.line(scene.language, scene.line_for(rep).text)
        at, _ = await self._say(page, pcm)
        page.marks["event"] = at
        played_before = page.agent_played_ms
        await asyncio.sleep(self.timing.observe_s)
        stopped = page.first_event(("stop",), at) is not None
        if kind == "noise":
            result.cut_in = stopped
            result.held = page.first_event(("held",), at) is not None
        elif kind == "barge_in":
            duck = page.first_event(("stop", "held"), at)
            result.duck_ms = None if duck is None else (duck - at) * 1000
        else:
            result.resumed = not stopped and page.agent_played_ms > played_before

    async def _work(self, page: FakePage, said_at: float, result: SceneResult) -> None:
        try:
            await self._work_steps(page, said_at, result)
        finally:
            result.turns.append(self._turn(page, said_at))

    async def _work_steps(self, page: FakePage, said_at: float, result: SceneResult) -> None:
        def since(kind: str, t: float) -> float | None:
            return page.first_event((kind,), t)

        result.tool_called = await self._wait(
            lambda: since("working_on", said_at) is not None, self.timing.work_start_s
        )
        began = since("working_on", said_at)
        if began is None:
            return
        page.marks["event"] = began
        await self._wait(lambda: since("working_off", began) is not None, self.timing.work_end_s)
        ended = since("working_off", began)
        if ended is None:
            result.error = "work_never_ended"
            return
        await self._wait(lambda: page.first_sound(ended) is not None, self.timing.after_work_s)
        heard = page.first_sound(ended)
        result.dead_air_ms = page.longest_silence_ms(began, heard or self.clock())
        # the page's cushion plays it a little later: wait for that too (simulated)
        player = page.heard
        await self._wait(lambda: player.first_sound(ended) is not None, self.timing.settle_s)
        heard_late = player.first_sound(ended)
        result.dead_air_heard_ms = player.longest_silence_ms(began, heard_late or self.clock())
        until = heard_late or self.clock()
        result.murmurs = sum(began <= t <= until for t in player.murmur_times)

    # --- helpers -------------------------------------------------------------------------

    async def _say(self, page: FakePage, pcm: bytes) -> tuple[float, float]:
        """Speak ``pcm`` and return when its first and its last frame went out."""
        line = page.speak(pcm)
        # a session that died (the server closed it) never sends the line: give up, not hang
        await asyncio.wait_for(line.done.wait(), line.frames * 0.02 + self.timing.ready_s)
        now = self.clock()
        return (line.first_t or now, line.last_t or now)

    async def _wait(self, condition: Callable[[], bool], timeout_s: float) -> bool:
        deadline = self.clock() + timeout_s
        while not condition():
            if self.clock() >= deadline:
                return False
            await asyncio.sleep(0.02)
        return True

    async def _agent_talks(self, page: FakePage) -> bool:
        target = page.agent_played_ms + self.timing.agent_talk_ms
        return await self._wait(lambda: page.agent_played_ms >= target, self.timing.talk_timeout_s)

    async def _finish(self, page: FakePage) -> None:
        """Let a reply play out: nothing queued and nothing new for ``settle_s``."""

        def settled() -> bool:
            last = page.arrivals[-1][0] if page.arrivals else -1e9
            return not page.queue and not page.clip and self.clock() - last >= self.timing.settle_s

        await self._wait(settled, self.timing.finish_s)

    def _turn(self, page: FakePage, stopped_at: float) -> Turn:
        reply = page.first_arrival(stopped_at)
        sound = page.first_sound(stopped_at)
        ack = any(kind == "ack" and t >= stopped_at for t, kind in page.events) and (
            sound is not None and (reply is None or sound < reply)
        )
        heard = page.heard.first_sound(stopped_at, ("agent",))
        return Turn(
            reply_ms=None if reply is None else (reply - stopped_at) * 1000,
            sound_ms=None if sound is None else (sound - stopped_at) * 1000,
            ack=ack,
            heard_ms=None if heard is None or reply is None else (heard - stopped_at) * 1000,
        )
