"""cadence-bench's sounds, the demo's key prompt and fake tool, and the bare baseline bridge.
No network: downloads and ``say`` are fakes."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cadence.bench import audio, serve
from cadence.bench.audio import SoundBank
from cadence.bench.baseline import BareGeminiLive
from cadence.bench.manifest import MANIFEST_PATH, NoiseClip, Work, parse_manifest
from cadence.local.demo import demo_work, scripted_work
from cadence.local.keys import KEY_NAME, KEY_PAGE, ensure_gemini_key
from cadence.locales import voice_en, voice_tr


def tone(seconds: float, rate: int = 16_000, level: float = 0.3, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * hz * t) * level * 32767).astype(np.int16)


def wav_bytes(samples: np.ndarray, rate: int, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


# --- PCM helpers ------------------------------------------------------------------------------


def test_frame_rms_trim_and_normalize() -> None:
    quiet, loud = np.zeros(1600, dtype=np.int16), tone(0.2)
    pcm = np.concatenate([quiet, loud, quiet]).tobytes()
    levels = audio.frame_rms(pcm)
    assert len(levels) == (1600 + 3200 + 1600) // 320
    assert levels[0] == 0.0
    trimmed = audio.trim(pcm)
    assert len(trimmed) == len(loud.tobytes())
    assert audio.trim(bytes(640)) == b""
    assert len(audio.trim(np.concatenate([loud, loud]).tobytes(), max_s=0.1)) == 0.1 * 32000
    levelled = audio.normalize(loud.tobytes(), 0.1)
    assert float(audio.frame_rms(levelled).max()) == pytest.approx(0.1, rel=0.02)
    assert audio.normalize(bytes(640), 0.1) == bytes(640)
    assert len(audio.frame_rms(b"\x00\x00")) == 0


def test_resample_and_wav_round_trip(tmp_path: Path) -> None:
    samples = tone(0.5, rate=44_100)
    out = audio.resample(samples, 44_100, 16_000)
    assert len(out) == 8000
    assert audio.resample(samples, 16_000, 16_000).dtype == np.int16
    stereo = np.stack([samples, samples // 2], axis=1).reshape(-1)
    mono, rate = audio.read_wav(wav_bytes(stereo, 44_100, channels=2))
    assert rate == 44_100
    assert len(mono) == len(samples)
    path = tmp_path / "two.wav"
    audio.write_wav(path, [samples[:100], samples[:50]], 44_100)
    back, rate = audio.read_wav(path.read_bytes())
    assert rate == 44_100
    assert len(back) == 100
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(1)
        handle.setframerate(8000)
        handle.writeframes(bytes(10))
    with pytest.raises(ValueError, match="16-bit"):
        audio.read_wav(buffer.getvalue())


def test_synthesize_runs_say_then_afconvert(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def run(command: list[str], check: bool) -> None:
        calls.append(command)
        if command[0] == "afconvert":
            Path(command[-1]).write_bytes(wav_bytes(tone(0.1), 16_000))

    monkeypatch.setattr(audio.shutil, "which", lambda name: f"/usr/bin/{name}")
    pcm = audio.synthesize("Merhaba [[slnc 600]] dünya", "Yelda", run=run)
    assert len(pcm) == 3200
    assert calls[0][:3] == ["say", "-v", "Yelda"]
    assert "Merhaba [[slnc 600]] dünya" in calls[0]
    assert calls[1][0] == "afconvert"
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="macOS"):
        audio.synthesize("x", "Yelda", run=run)


def test_speech_is_cached_by_voice_and_text(tmp_path: Path) -> None:
    made: list[tuple[str, str]] = []

    def synth(text: str, voice: str) -> bytes:
        made.append((text, voice))
        return np.concatenate([np.zeros(800, dtype=np.int16), tone(0.3)]).tobytes()

    first = audio.speech("Evet.", "Yelda", cache=tmp_path, synth=synth)
    again = audio.speech("Evet.", "Yelda", cache=tmp_path, synth=synth)
    other = audio.speech("Evet.", "Samantha", cache=tmp_path, synth=synth)
    assert first == again == other
    assert made == [("Evet.", "Yelda"), ("Evet.", "Samantha")]
    assert float(audio.frame_rms(first).max()) == pytest.approx(audio.SPEECH_PEAK_RMS, rel=0.02)
    with pytest.raises(RuntimeError, match="silence"):
        audio.speech("x", "Yelda", cache=tmp_path, synth=lambda t, v: bytes(3200))


def test_noise_is_downloaded_once_checked_and_refused_when_it_does_not_match(
    tmp_path: Path,
) -> None:
    data = wav_bytes(np.concatenate([np.zeros(44_100, dtype=np.int16), tone(3.0, 44_100)]), 44_100)
    clip = NoiseClip("cough", "1-1-A-24.wav", hashlib.sha256(data).hexdigest())
    urls: list[str] = []

    def fetch(url: str) -> bytes:
        urls.append(url)
        return data

    pcm = audio.noise(clip, "abc", cache=tmp_path, fetch=fetch)
    assert urls == [audio.ESC50_URL.format(commit="abc", file="1-1-A-24.wav")]
    assert len(pcm) <= audio.NOISE_MAX_S * 32000  # the burst, not five seconds
    assert float(audio.frame_rms(pcm).max()) == pytest.approx(audio.NOISE_PEAK_RMS, rel=0.02)
    audio.noise(clip, "abc", cache=tmp_path, fetch=fetch)
    assert len(urls) == 1  # cached
    (tmp_path / "esc50" / clip.file).write_bytes(b"cut")  # a damaged copy is fetched again
    audio.noise(clip, "abc", cache=tmp_path, fetch=fetch)
    assert len(urls) == 2
    wrong = NoiseClip("cough", "1-2-A-24.wav", "0" * 64)
    with pytest.raises(RuntimeError, match="checksum"):
        audio.noise(wrong, "abc", cache=tmp_path, fetch=fetch)
    assert not (tmp_path / "esc50" / wrong.file).exists()


def test_cache_dir_follows_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert audio.cache_dir() == tmp_path / "cadence" / "bench"


def test_sound_bank_fills_pauses_and_rotates_noises(tmp_path: Path) -> None:
    datas = [wav_bytes(tone(0.5, 44_100, hz=200 + 100 * i), 44_100) for i in range(2)]
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["esc50"]["clips"] = [
        {"kind": "cough", "file": f"c{i}.wav", "sha256": hashlib.sha256(d).hexdigest()}
        for i, d in enumerate(datas)
    ]
    raw["languages"] = [
        {
            **raw["languages"][0],
            "scenes": [
                s for s in raw["languages"][0]["scenes"] if s.get("noise", "cough") == "cough"
            ],
        }
    ]
    manifest = parse_manifest(raw)
    by_url = {
        audio.ESC50_URL.format(commit=manifest.esc50_commit, file=f"c{i}.wav"): d
        for i, d in enumerate(datas)
    }
    spoken: list[str] = []

    def synth(text: str, voice: str) -> bytes:
        spoken.append(f"{voice}:{text}")
        return tone(0.2).tobytes()

    bank = SoundBank(manifest, cache=tmp_path, synth=synth, fetch=by_url.__getitem__)
    bank.line("tr", "Bugün [[slnc {pause}]] gittim.", 600)
    assert spoken == ["Yelda:Bugün [[slnc 600]] gittim."]
    assert bank.noise("cough", 0) != bank.noise("cough", 1)
    assert bank.noise("cough", 2) == bank.noise("cough", 0)


# --- the key prompt ---------------------------------------------------------------------------


def test_a_key_in_the_environment_is_used_as_it_is() -> None:
    env = {KEY_NAME: " abc "}
    assert ensure_gemini_key(env, ask=pytest.fail, interactive=lambda: True) == "abc"


def test_a_missing_key_is_asked_for_hidden_and_kept_in_the_process_only() -> None:
    env: dict[str, str] = {}
    out = io.StringIO()
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return "  secret-key \n"

    assert ensure_gemini_key(env, ask=ask, interactive=lambda: True, out=out) == "secret-key"
    assert env[KEY_NAME] == "secret-key"
    assert prompts == ["Gemini API key (hidden): "]
    assert KEY_PAGE in out.getvalue()
    assert "secret" not in out.getvalue()


def test_no_terminal_or_no_answer_stops_with_a_message() -> None:
    with pytest.raises(SystemExit, match=r"aistudio\.google\.com"):
        ensure_gemini_key({}, ask=pytest.fail, interactive=lambda: False)
    with pytest.raises(SystemExit, match="No key given"):
        ensure_gemini_key({}, ask=lambda _: "", interactive=lambda: True, out=io.StringIO())

    def interrupted(_: str) -> str:
        raise EOFError

    with pytest.raises(SystemExit, match="No key given"):
        ensure_gemini_key({}, ask=interrupted, interactive=lambda: True, out=io.StringIO())


def test_the_default_environment_is_the_process_one(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    # setenv first so monkeypatch remembers the original state, then remove it: the key that
    # ensure_gemini_key writes is undone after the test, whether or not one was set before.
    monkeypatch.setenv(KEY_NAME, "before")
    monkeypatch.delenv(KEY_NAME)
    assert ensure_gemini_key(ask=lambda _: "k", interactive=lambda: True, out=io.StringIO()) == "k"
    assert os.environ[KEY_NAME] == "k"


# --- the scripted tool ------------------------------------------------------------------------


async def test_scripted_work_says_its_steps_then_answers() -> None:
    said: list[str] = []

    async def on_status(text: str) -> None:
        said.append(text)

    work = scripted_work(0.03, ("one", "two"), "done")
    assert await work("anything", on_status) == "done"
    assert said == ["one", "two"]
    assert await work("anything", None) == "done"


def test_both_copies_have_demo_lines_and_a_copy_without_them_has_no_demo() -> None:
    for copy in (voice_tr.COPY, voice_en.COPY):
        assert copy.demo_status
        assert copy.demo_result
        assert demo_work(copy, seconds=0.01) is not None
    from dataclasses import replace

    with pytest.raises(ValueError, match="no demo lines"):
        demo_work(replace(voice_en.COPY, demo_result=""))


# --- the demo's command line ------------------------------------------------------------------


def test_a_taken_port_is_said_plainly_before_any_key_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket
    import sys

    from cadence.local import __main__ as voice

    monkeypatch.setattr(voice, "run_gemini", pytest.fail)  # stops before the key prompt
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        monkeypatch.setattr(sys, "argv", ["cadence-voice", "--gemini", "--port", str(port)])
        with pytest.raises(SystemExit, match=rf"Port {port} is already in use.*--port {port + 1}"):
            voice.main()
    voice.check_port(port)  # free again: no exit


def test_a_port_taken_after_the_check_gives_the_same_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from aiohttp import web

    from cadence.local import __main__ as voice

    def busy(*_: Any, **__: Any) -> None:
        raise OSError(errno.EADDRINUSE, "address in use")

    def other(*_: Any, **__: Any) -> None:
        raise OSError(errno.EACCES, "permission denied")

    monkeypatch.setattr(web, "run_app", busy)
    with pytest.raises(SystemExit, match="Port 8780 is already in use"):
        voice.serve(web.Application(), 8780)
    monkeypatch.setattr(web, "run_app", other)
    with pytest.raises(PermissionError):
        voice.serve(web.Application(), 8780)


@pytest.mark.parametrize("demo", [True, False])
def test_demo_work_says_on_startup_that_the_demo_tool_is_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], demo: bool
) -> None:
    from aiohttp import web

    from cadence.local import __main__ as voice

    monkeypatch.setenv(KEY_NAME, "test-key")

    def serve(app: web.Application, port: int) -> None:
        asyncio.run(app.on_startup[-1](app))  # the announcement, without serving

    monkeypatch.setattr(voice, "serve", serve)
    from cadence.locales import voice_tr

    voice.run_gemini(voice_tr.COPY, 18999, None, open_page=False, to_dot=False, demo=demo)
    out = capsys.readouterr().out
    assert "is on http://127.0.0.1:18999" in out
    assert ("Demo tool is on" in out) is demo


@pytest.mark.parametrize("flag", [True, False])
def test_test_controls_reach_the_gemini_server(monkeypatch: pytest.MonkeyPatch, flag: bool) -> None:
    import sys

    from aiohttp import web

    from cadence import voice as agent
    from cadence.local import __main__ as voice

    monkeypatch.setenv(KEY_NAME, "test-key")
    seen: dict[str, Any] = {}
    build = agent.build_app

    def spy(factory: Any, **options: Any) -> web.Application:
        seen.update(options)
        return build(factory, **options)

    monkeypatch.setattr(agent, "build_app", spy)
    monkeypatch.setattr(voice, "serve", lambda app, port: None)
    monkeypatch.setattr(voice, "check_port", lambda port: None)
    argv = ["cadence-voice", "--gemini", "--port", "18997"] + (["--test-controls"] if flag else [])
    monkeypatch.setattr(sys, "argv", argv)
    voice.main()
    assert seen["test_controls"] is flag


@pytest.mark.parametrize("flag", [True, False])
def test_the_addressee_judge_flag_reaches_the_gemini_agent(
    monkeypatch: pytest.MonkeyPatch, flag: bool
) -> None:
    import sys

    from cadence import voice as agent
    from cadence.local import __main__ as voice

    monkeypatch.setenv(KEY_NAME, "test-key")
    monkeypatch.delenv("CADENCE_ADDRESSEE_JUDGE", raising=False)
    made: list[agent.VoiceAgent] = []
    app = agent.VoiceAgent.app

    def spy(self: agent.VoiceAgent, **options: Any) -> Any:
        made.append(self)
        return app(self, **options)

    monkeypatch.setattr(agent.VoiceAgent, "app", spy)
    monkeypatch.setattr(voice, "serve", lambda app, port: None)
    monkeypatch.setattr(voice, "check_port", lambda port: None)
    argv = ["cadence-voice", "--gemini", "--port", "18996"]
    monkeypatch.setattr(sys, "argv", argv + (["--addressee-judge"] if flag else []))
    voice.main()
    # the flag passes True; without it None leaves it to CADENCE_ADDRESSEE_JUDGE (unset: off)
    assert made[0].addressee_judge is (True if flag else None)
    judge = made[0]._addressee_judge()
    assert (judge is not None) is flag


def test_every_cadence_bench_option_has_help() -> None:
    from cadence.bench import cli

    out = io.StringIO()
    with pytest.raises(SystemExit), contextlib.redirect_stdout(out):
        cli.parse_args(["--help"])
    text = " ".join(out.getvalue().split())
    for words in ("first port of the servers", "Gemini Live model id", "JSON report", "WAV"):
        assert words in text


async def test_the_bench_task_is_the_manifests() -> None:
    work = serve.canned_work(Work(0.02, ("a",), "result"))
    assert await work("x", None) == "result"
    assert serve.copy_for("voice_en") is voice_en.COPY


def test_both_arms_build_an_app_and_an_unknown_arm_is_refused() -> None:
    work = Work(0.01, (), "r")
    for arm in serve.ARMS:
        app = serve.build_arm_app(arm, voice_tr.COPY, work)
        assert any(r.resource and r.resource.canonical == "/ws" for r in app.router.routes())
    with pytest.raises(ValueError, match="arm is one of"):
        serve.build_arm_app("maybe", voice_tr.COPY, work)


# --- the bare baseline ------------------------------------------------------------------------


class FakeWs:
    closed = False

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_str(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def close(self) -> None:
        self.closed = True


class Page:
    def __init__(self) -> None:
        self.texts: list[dict[str, Any]] = []

    async def send_bytes(self, pcm: bytes) -> None:
        pass

    async def send_text(self, text: str) -> None:
        self.texts.append(json.loads(text))


def bare(work: Any = None, voice: str | None = "Kore") -> tuple[BareGeminiLive, FakeWs, Page]:
    page = Page()
    bridge = BareGeminiLive(
        page.send_bytes, page.send_text, voice=voice, work=work, copy=voice_tr.COPY
    )
    ws = FakeWs()
    bridge._ws = ws
    return bridge, ws, page


def test_the_baseline_setup_is_stock_gemini_live() -> None:
    bridge, _, _ = bare(work=scripted_work(0.0, (), "r"))
    setup = bridge._setup()["setup"]
    assert "systemInstruction" not in setup  # no persona
    assert "realtimeInputConfig" not in setup  # Google's own turn detection, defaults
    assert setup["model"] == "models/gemini-4-live"
    assert setup["generationConfig"]["speechConfig"]["languageCode"] == "tr-TR"
    assert setup["tools"][0]["functionDeclarations"][0]["name"] == voice_tr.COPY.tool_name
    talk_only, _, _ = bare(voice=None)
    plain = talk_only._setup()["setup"]
    assert "tools" not in plain
    assert plain["generationConfig"] == {"responseModalities": ["AUDIO"]}


async def test_the_baseline_sends_every_frame_and_no_listening_sounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge, ws, page = bare()

    async def connect() -> None:
        pass

    monkeypatch.setattr(bridge, "_connect", connect)
    await bridge.start()
    assert [t["type"] for t in page.texts] == ["turns", "state"]
    assert page.texts[0]["own"] is False
    await bridge.feed_mic(bytes(640))  # silence goes to Google too: no speech gate
    await bridge.feed_mic(b"\x01\x02" * 320)
    assert len([m for m in ws.sent if "audio" in m["realtimeInput"]]) == 2
    ws.closed = True
    await bridge.feed_mic(bytes(640))
    assert len(ws.sent) == 2


async def test_the_baseline_tool_answers_once_without_progress_lines() -> None:
    said: list[str] = []

    async def work(request: str, on_status: Any) -> str:
        said.append(request)
        assert on_status is None
        return "sunny"

    bridge, ws, page = bare(work=work)
    await bridge._run_tool({"id": "1", "name": "ask_dot", "args": {"request": "hava"}})
    assert said == ["hava"]
    assert [t["on"] for t in page.texts if t["type"] == "working"] == [True, False]
    (response,) = ws.sent[-1]["toolResponse"]["functionResponses"]
    assert response["response"]["result"] == "sunny"
    assert "willContinue" not in response


async def test_a_failing_baseline_tool_answers_with_the_copys_failure() -> None:
    async def work(request: str, on_status: Any) -> str:
        raise OSError("down")

    bridge, ws, _ = bare(work=work)
    await bridge._run_tool({"id": "1", "args": {}})
    assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["response"]["result"] == (
        voice_tr.COPY.work_failed
    )
    no_work, ws2, _ = bare()
    await no_work._run_tool({"id": "2", "args": {}})
    assert ws2.sent[-1]["toolResponse"]["functionResponses"][0]["response"]["result"] == (
        voice_tr.COPY.work_failed
    )


async def test_a_cancelled_baseline_tool_still_ends_its_working_mark() -> None:
    started = asyncio.Event()

    async def work(request: str, on_status: Any) -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    bridge, _, page = bare(work=work)
    task = asyncio.create_task(bridge._run_tool({"id": "1", "args": {}}))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [t["on"] for t in page.texts if t["type"] == "working"] == [True, False]
