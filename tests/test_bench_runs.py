"""cadence-bench's virtual page, scenes and command line against a scripted local voice server
(the real page protocol through ``build_app``, no model, no network beyond this machine)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from cadence.bench import cli
from cadence.bench.audio import SoundBank, frame_rms
from cadence.bench.manifest import MANIFEST_PATH, Manifest, parse_manifest
from cadence.bench.page import FakePage, load_ack_clips
from cadence.bench.scenes import SceneResult, SceneRunner, Timing
from cadence.local import protocol
from cadence.local.server import build_app

FAST = Timing(
    ready_s=3.0,
    agent_talk_ms=300.0,
    talk_timeout_s=3.0,
    observe_s=0.6,
    reply_wait_s=0.6,
    finish_s=3.0,
    settle_s=0.2,
    work_start_s=2.0,
    work_end_s=3.0,
    after_work_s=2.0,
)


def loud(seconds: float) -> bytes:
    samples = np.arange(int(seconds * 16_000)) / 16_000
    return (np.sin(samples * 2 * np.pi * 220) * 9000).astype(np.int16).tobytes()


LOUD = loud(0.3)  # a noise or an "evet": shorter than the scripted agent's 0.5 s floor
LINE = loud(0.9)  # a sentence: long enough for a listening sound (0.7 s)


class ScriptedAgent:
    """Answers 0.5 s after the user stops with 1.5 s of audio. ``own`` behaves like Cadence (the
    gate opens on a voice over the agent, a short one gets ``resume``, a long one ``stop``);
    otherwise like a bare bridge (any sound over the agent gets ``stop``). A line with "work"
    in the scene (``work_next``) runs a 0.4 s tool first."""

    def __init__(self, ws: web.WebSocketResponse, *, own: bool, work: bool) -> None:
        self.send_bytes, self.send_text = ws.send_bytes, ws.send_str
        self.own, self.work = own, work
        self.loud_frames = self.quiet_ms = self.over_frames = 0
        self.task: asyncio.Task[None] | None = None
        self.gate = False
        self.played: list[dict[str, Any]] = []

    async def start(self) -> None:
        if self.own:
            await self.send_text(protocol.acks("Kore"))
        await self.send_text(protocol.turns(own=self.own))
        await self.send_text(protocol.state("listening"))

    def talking(self) -> bool:
        return self.task is not None and not self.task.done()

    async def feed_mic(self, pcm: bytes) -> None:
        loud = float(frame_rms(pcm)[0]) > 0.05
        if loud:
            self.quiet_ms = 0
            self.loud_frames += 1
            if self.own and not self.gate:
                self.gate = True
                await self.send_text(protocol.gate(is_open=True))
            if self.talking():
                self.over_frames += 1
                if not self.own or self.over_frames >= 25:
                    await self.cut()
            return
        self.quiet_ms += 20
        if self.gate and self.quiet_ms == 200:
            self.gate = False
            await self.send_text(protocol.gate(is_open=False))
            if self.talking() and self.over_frames:
                self.over_frames = 0
                await self.send_text(protocol.resume())
        if self.loud_frames >= 5 and self.quiet_ms == 500 and not self.talking():
            self.task = asyncio.create_task(self.answer(self.work))
            self.loud_frames = self.over_frames = 0

    async def cut(self) -> None:
        assert self.task is not None
        self.task.cancel()
        self.over_frames = 0
        await self.send_text(protocol.stop())

    async def answer(self, work: bool) -> None:
        if work:
            await self.send_text(protocol.working(on=True))
            await asyncio.sleep(0.4)
            await self.send_text(protocol.working(on=False))
        await self.send_text(protocol.speech("start", 1))
        for _ in range(15):  # sent at once, "talking" while the page plays it
            await self.send_bytes(bytes(4800))
        await asyncio.sleep(1.5)
        await self.send_text(protocol.speech("end", 1))

    def note_played(self, message: dict[str, Any]) -> None:
        self.played.append(message)

    async def say(self, text: str) -> int:
        return 0

    async def aclose(self) -> None:
        if self.task is not None:
            self.task.cancel()


def make_manifest(tmp_path: Path) -> tuple[Manifest, SoundBank]:
    noise_wav = tmp_path / "noise.wav"
    import wave

    with wave.open(str(noise_wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(LOUD)
    data = noise_wav.read_bytes()
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["esc50"]["clips"] = [
        {"kind": kind, "file": f"{kind}.wav", "sha256": hashlib.sha256(data).hexdigest()}
        for kind in ("cough", "sneeze", "click", "keyboard", "knock")
    ]
    manifest = parse_manifest(raw)

    def synth(text: str, voice: str) -> bytes:
        if "[[slnc" in text:  # a pause long enough for the scripted agent to jump in
            return LINE + bytes(32_000) + LINE
        return LOUD if len(text) <= 6 else LINE

    return manifest, SoundBank(manifest, cache=tmp_path, synth=synth, fetch=lambda _: data)


@pytest.fixture
async def servers() -> AsyncIterator[dict[str, str]]:
    started: list[TestServer] = []
    urls: dict[str, str] = {}
    for arm, own in (("on", True), ("off", False)):

        def factory(ws: web.WebSocketResponse, own: bool = own) -> ScriptedAgent:
            return ScriptedAgent(ws, own=own, work=ws.get("voice") == "work")

        server = TestServer(build_app(factory))
        await server.start_server()
        started.append(server)
        urls[arm] = str(server.make_url("")).rstrip("/")
    yield urls
    for server in started:
        await server.close()


def scene(manifest: Manifest, scene_id: str) -> Any:
    return next(s for s in manifest.select() if s.id == scene_id)


async def run(
    runner: SceneRunner, url: str, manifest: Manifest, scene_id: str, arm: str, **kw: Any
) -> SceneResult:
    return await runner.run(url, scene(manifest, scene_id), arm, 0, **kw)


async def test_noise_yield_and_barge_in_with_and_without_cadence(
    servers: dict[str, str], tmp_path: Path
) -> None:
    manifest, sounds = make_manifest(tmp_path)
    runner = SceneRunner(sounds, timing=FAST)
    on = await run(
        runner, servers["on"], manifest, "tr-noise-cough", "on", recording=tmp_path / "r.wav"
    )
    off = await run(runner, servers["off"], manifest, "tr-noise-cough", "off")
    assert (on.error, off.error) == (None, None)
    assert on.cut_in is False  # held on the gate, then resumed
    assert on.held is True  # ...which the user hears as a short pause
    assert off.cut_in is True  # a bare bridge stops on any sound
    assert off.held is False  # no gate, nothing to pause on
    assert on.turns[0].reply_ms is not None
    assert on.turns[0].reply_ms > 150
    assert on.turns[0].ack  # the page played a listening sound before the reply
    assert on.turns[0].sound_ms is not None
    assert on.turns[0].sound_ms < on.turns[0].reply_ms
    assert not off.turns[0].ack  # no `acks` message: no listening sound
    assert (tmp_path / "r.wav").is_file()
    marks = json.loads((tmp_path / "r.json").read_text())["marks_s"]
    assert marks["event"] > 0

    resumed, restarted, ducked, stopped = await asyncio.gather(
        run(runner, servers["on"], manifest, "tr-yield-evet", "on"),
        run(runner, servers["off"], manifest, "tr-yield-evet", "off"),
        run(runner, servers["on"], manifest, "tr-barge-in", "on"),
        run(runner, servers["off"], manifest, "tr-barge-in", "off"),
    )
    assert resumed.resumed is True
    assert restarted.resumed is False

    assert ducked.duck_ms is not None
    assert ducked.duck_ms < 200
    assert stopped.duck_ms is not None
    assert stopped.duck_ms < 200


async def test_midpause_side_talk_and_work(servers: dict[str, str], tmp_path: Path) -> None:
    manifest, sounds = make_manifest(tmp_path)
    runner = SceneRunner(sounds, timing=FAST)
    cut, talk, work, none = await asyncio.gather(
        run(runner, servers["on"], manifest, "tr-midpause-1000", "on"),
        run(runner, servers["on"], manifest, "tr-side-talk", "on"),
        # the bare server: no listening sound fills the 0.4 s tool
        run(runner, servers["off"], manifest, "tr-work", "off", voice="work"),
        run(runner, servers["on"], manifest, "tr-work", "on"),
    )
    assert cut.cut_in is True  # the scripted agent answers in the pause
    assert cut.turns == []

    assert [line["expect"] for line in talk.lines] == ["speak", "quiet", "quiet", "speak"]
    assert all(line["answered"] for line in talk.lines)  # it answers everyone
    assert len(talk.turns) == 2

    assert work.tool_called is True
    assert work.dead_air_ms is not None
    assert 300 <= work.dead_air_ms <= 800
    assert len(work.turns) == 1

    assert none.tool_called is False
    assert none.dead_air_ms is None


async def test_a_server_that_never_answers_or_is_gone(tmp_path: Path) -> None:
    manifest, sounds = make_manifest(tmp_path)
    runner = SceneRunner(sounds, timing=FAST)

    class Silent(ScriptedAgent):
        async def answer(self, work: bool) -> None:
            return

    server = TestServer(build_app(lambda ws: Silent(ws, own=True, work=False)))
    await server.start_server()
    try:
        url = str(server.make_url("")).rstrip("/")
        result = await run(runner, url, manifest, "tr-barge-in", "on")
        assert result.error == "no_reply"
    finally:
        await server.close()
    gone = await run(runner, "http://127.0.0.1:9", manifest, "tr-barge-in", "on")
    assert gone.error is not None
    assert gone.session_s >= 0


def test_page_rules_without_a_server() -> None:
    page = FakePage(ws=None)
    page.on_message({"type": "turns", "own": True}, 0.0)
    page.queue.extend(bytes(9600))
    page.on_message({"type": "gate", "open": True}, 1.0)
    assert page.held
    assert page.hold_until == pytest.approx(3.5)
    page.tick(bytes(640), 2.0)
    assert page.ticks[-1].source == ""  # held: nothing plays
    page.tick(bytes(640), 3.6)  # the page's own fallback resume
    assert not page.held
    assert page.ticks[-1].source == "agent"
    page.on_message({"type": "stop"}, 4.0)
    assert not page.queue
    page.clip.extend(bytes(960))
    page.on_message({"type": "gate", "open": True}, 5.0)
    assert not page.clip  # a listening sound alone is just dropped
    page.on_message({"type": "gate", "open": False}, 5.1)
    page.on_message({"type": "caption", "who": "agent", "text": "merhaba"}, 5.2)
    page.on_message({"type": "speech", "phase": "start", "id": 3}, 5.3)
    assert page.captions["agent"] == "merhaba"
    assert page.report()["id"] == 3
    page.ticks.clear()
    assert page.longest_silence_ms(0.0, 10.0) == 0.0
    assert page.first_sound(0.0) is None
    line = page.speak(b"")
    assert line.done.is_set()


def test_ack_clips_of_the_shipped_voice() -> None:
    clips = load_ack_clips("Kore")
    assert clips
    assert all(len(clip) > 960 for clip in clips)
    assert load_ack_clips("no-such-voice") == []


async def test_the_command_line_end_to_end_against_running_servers(
    servers: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    manifest, sounds = make_manifest(tmp_path)
    monkeypatch.setattr(cli, "load_manifest", lambda: manifest)
    monkeypatch.setattr(cli, "SoundBank", lambda _: sounds)
    monkeypatch.setattr(cli, "Timing", lambda: FAST)
    monkeypatch.setattr(cli, "machine", lambda: "test machine")
    monkeypatch.setattr(cli, "wait_for_quiet_machine", lambda: None)  # the host may be busy
    argv = [
        "--only", "tr-noise-cough", "--only", "tr-yield-evet", "--reps", "1",
        "--on-url", servers["on"], "--off-url", servers["off"],
        "--out", str(tmp_path / "out"), "--recordings", str(tmp_path / "rec"),
    ]  # fmt: skip
    code = await asyncio.to_thread(cli.main, argv)
    assert code == 0
    (json_path,) = (tmp_path / "out").glob("*.json")
    report = json.loads(json_path.read_text())
    assert report["run"]["sessions"] == 4
    assert report["run"]["usage"]["on"]["sessions"] == 2
    scores = report["scores"]["tr"]
    assert scores["on"]["false_cut_in"] == {"n": 1, "count": 0}
    assert scores["off"]["false_cut_in"] == {"n": 1, "count": 1}
    assert scores["on"]["yield_resumed"] == {"n": 1, "count": 1}
    md = json_path.with_suffix(".md").read_text()
    assert "| False cut-in on noises | 1/1 | 0/1 |" in md
    assert sorted(p.name for p in (tmp_path / "rec").rglob("*.wav"))
    out = capsys.readouterr().out
    assert "on  tr-noise-cough" in out
    assert "cut_in=False" in out


def test_prepare_only_and_argument_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest, sounds = make_manifest(tmp_path)
    monkeypatch.setattr(cli, "load_manifest", lambda: manifest)
    monkeypatch.setattr(cli, "SoundBank", lambda _: sounds)
    assert cli.main(["--prepare", "--quick"]) == 0
    args = cli.parse_args(["--quick"])
    assert (args.reps, args.arms) == (1, ["off", "on"])
    assert cli.parse_args([]).reps == 3
    for bad in (["--arms", "maybe"], ["--reps", "-1"]):
        with pytest.raises(SystemExit):
            cli.parse_args(bad)
    assert cli.main(["--quick", "--lang", "en", "--prepare"]) == 2  # en has no quick scenes


def test_summary_lines_and_the_machine_line() -> None:
    result = SceneResult("tr-x", "noise", "tr", "on", 0, cut_in=True, duck_ms=120.4)
    assert cli.summary_line(result) == "cut_in=True duck_ms=120"
    assert cli.summary_line(SceneResult("tr-x", "noise", "tr", "on", 0, error="no_reply")) == (
        "error no_reply"
    )
    assert cli.summary_line(SceneResult("tr-x", "noise", "tr", "on", 0)) == "no outcome"
    assert "load" in cli.machine()
    assert cli.healthy("http://127.0.0.1:9") is False


def test_waiting_for_a_quiet_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = iter([9.0, 9.0, 2.0])
    current = [9.0]

    def getloadavg() -> tuple[float, float, float]:
        current[0] = next(loads, 2.0)
        return (current[0], 0.0, 0.0)

    slept: list[float] = []
    monkeypatch.setattr(cli.os, "getloadavg", getloadavg)
    monkeypatch.setattr(cli.time, "sleep", slept.append)
    cli.wait_for_quiet_machine(max_load=8.0, poll_s=1.0)
    assert slept == [1.0]
