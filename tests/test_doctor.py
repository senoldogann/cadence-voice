"""``cadence doctor``: the static plan, the local-server check and the live probes (with fakes)."""

import asyncio
import contextlib
import socket
import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from livekit import rtc
from livekit.agents import stt

from cadence import doctor
from cadence.doctor import (
    Level,
    LocalEndpoint,
    Probe,
    check_endpoint,
    check_plan,
    failed_probe,
    local_endpoints,
    primary_failed,
    run,
    run_live_probes,
    understood_ratio,
)
from cadence.locales import ENGLISH, TURKISH
from cadence.providers import build
from cadence.providers.spec import Kind, ProviderSpec, resolve
from cadence.settings import Settings

LIVEKIT = {
    "LIVEKIT_URL": "wss://x.livekit.cloud",
    "LIVEKIT_API_KEY": "k",
    "LIVEKIT_API_SECRET": "s",
}


def levels(lines):
    return [line.level for line in lines]


def texts(lines):
    return "\n".join(line.text for line in lines)


# ---------------------------------------------------------------------------- static plan


def test_with_only_the_livekit_key_every_kind_runs_but_none_has_failover():
    _, lines = check_plan(Settings(), LIVEKIT)
    assert Level.FAIL not in levels(lines)
    assert texts(lines).count("has no failover") == 3


def test_more_keys_remove_the_failover_warnings():
    env = {**LIVEKIT, "DEEPGRAM_API_KEY": "d", "CARTESIA_API_KEY": "c", "ANTHROPIC_API_KEY": "a"}
    _, lines = check_plan(Settings(), env)
    assert Level.WARN not in levels(lines)
    assert "STT primary: deepgram:nova-3" in texts(lines)
    assert "STT failover: inference:deepgram/nova-3" in texts(lines)


def test_missing_livekit_variables_are_named():
    _, lines = check_plan(Settings(), {"DEEPGRAM_API_KEY": "d"})
    failure = next(line for line in lines if line.level is Level.FAIL)
    assert "LIVEKIT_URL" in failure.text
    assert "LIVEKIT_API_SECRET" in failure.text


def test_a_kind_without_any_usable_provider_fails_and_says_what_to_set():
    _, lines = check_plan(Settings(stt="deepgram:nova-3"), LIVEKIT)
    failure = next(line for line in lines if line.level is Level.FAIL)
    assert failure.text.startswith("STT:")
    assert "DEEPGRAM_API_KEY" in failure.text


def test_skipped_entries_say_which_variable_would_enable_them():
    _, lines = check_plan(Settings(), LIVEKIT)
    assert "STT skipped: deepgram:nova-3 (set DEEPGRAM_API_KEY)" in texts(lines)


def test_the_echo_backend_is_reported_as_information_not_as_a_problem():
    _, lines = check_plan(Settings(), {**LIVEKIT, "BOT_API_URL": "https://bot.example/ask"})
    assert "bot backend: BOT_API_URL is set" in texts(lines)
    _, lines = check_plan(Settings(), LIVEKIT)
    assert any(line.level is Level.INFO and "echo" in line.text for line in lines)


def test_the_local_profile_depends_on_three_servers():
    cfg = Settings(profile="local")
    resolutions, _ = check_plan(cfg, {})
    assert local_endpoints(cfg, resolutions) == {
        "local STT server": LocalEndpoint("local STT server", cfg.local_stt_url, primary=True),
        "local TTS server": LocalEndpoint("local TTS server", cfg.local_tts_url, primary=True),
        "Ollama": LocalEndpoint("Ollama", cfg.ollama_url, primary=True),
    }


def test_a_local_server_that_only_backs_up_a_cloud_primary_is_not_primary():
    cfg = Settings(stt="deepgram:nova-3, local:small")
    resolutions, _ = check_plan(cfg, {**LIVEKIT, "DEEPGRAM_API_KEY": "d"})
    assert local_endpoints(cfg, resolutions)["local STT server"].primary is False


def test_cloud_chains_depend_on_no_local_server():
    resolutions, _ = check_plan(Settings(), LIVEKIT)
    assert local_endpoints(Settings(), resolutions) == {}


# ---------------------------------------------------------------------------- local servers


async def test_a_server_that_answers_is_ok_even_when_it_says_not_found():
    app = web.Application()
    server = TestServer(app)  # no routes: every path answers 404, which still proves a listener
    await server.start_server()
    try:
        endpoint = LocalEndpoint("Ollama", f"http://127.0.0.1:{server.port}/v1", primary=True)
        line = await check_endpoint(endpoint)
    finally:
        await server.close()
    assert line.level is Level.OK
    assert "HTTP 404" in line.text


def closed_port_url():
    with contextlib.closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}/v1"


async def test_a_closed_port_fails_for_a_primary():
    line = await check_endpoint(LocalEndpoint("Ollama", closed_port_url(), primary=True))
    assert line.level is Level.FAIL
    assert "does not answer" in line.text


async def test_a_closed_port_only_warns_for_a_failover():
    line = await check_endpoint(LocalEndpoint("Ollama", closed_port_url(), primary=False))
    assert line.level is Level.WARN
    assert "only a failover" in line.text


# ---------------------------------------------------------------------------- loopback scoring


def test_understood_ratio_counts_the_share_of_expected_words_that_came_back():
    expected = "Merhaba, bugün hava çok güzel"
    assert understood_ratio(TURKISH, expected, "merhaba bugün hava çok güzel") == 1.0
    assert understood_ratio(TURKISH, expected, "merhaba bugün") == pytest.approx(0.4)
    assert understood_ratio(TURKISH, expected, "") == 0.0


def test_understood_ratio_follows_the_locales_lowercasing():
    # Capital I must become dotless ı in Turkish, or "ISIK" would never match "ışık".
    assert understood_ratio(TURKISH, "ışık", "IŞIK") == 1.0
    assert understood_ratio(ENGLISH, "Hello", "HELLO") == 1.0


def test_a_failed_probe_keeps_one_short_line():
    probe = failed_probe(
        ProviderSpec(Kind.LLM, "openai", "x"), RuntimeError("first line\nsecond line " + "x" * 400)
    )
    assert probe.ok is False
    assert "\n" not in probe.detail
    assert len(probe.detail) <= 200
    assert probe.detail.startswith("RuntimeError: first line")


# ---------------------------------------------------------------------------- live probes (fakes)


class _Context:
    """An async context manager that is also an async iterator over ``items``."""

    def __init__(self, items):
        self._items = list(items)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for item in self._items:
            yield item


def silent_frame(seconds=0.5):
    return rtc.AudioFrame.create(16000, 1, int(16000 * seconds))


class FakeLLM:
    def chat(self, *, chat_ctx):
        delta = SimpleNamespace(content="Merhaba nasıl yardımcı olabilirim")
        return _Context([SimpleNamespace(delta=delta)])


class FakeTTS:
    def __init__(self, frames=None):
        self.spoken: list[str] = []
        self._frames = frames if frames is not None else [silent_frame()]

    def synthesize(self, text):
        self.spoken.append(text)
        return _Context([SimpleNamespace(frame=frame) for frame in self._frames])


class FakeBatchSTT:
    capabilities = SimpleNamespace(streaming=False)

    def __init__(self, transcript):
        self.transcript = transcript
        self.heard_seconds = 0.0

    async def recognize(self, *, buffer, language):
        self.heard_seconds = buffer.duration
        return SimpleNamespace(alternatives=[SimpleNamespace(text=self.transcript)])


class FakeStreamingSTT:
    capabilities = SimpleNamespace(streaming=True)

    def __init__(self, transcript):
        self.transcript = transcript
        self.stream_object = None

    def stream(self, *, language):
        self.stream_object = _FakeSTTStream(self.transcript)
        return self.stream_object


class _FakeSTTStream(_Context):
    def __init__(self, transcript):
        event = SimpleNamespace(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[SimpleNamespace(text=transcript)],
        )
        super().__init__([event])
        self.frames = []
        self.ended = False
        self.closed = False

    def push_frame(self, frame):
        self.frames.append(frame)

    def end_input(self):
        self.ended = True

    async def aclose(self):
        self.closed = True


def install(monkeypatch, *, llm=None, tts=None, stts=None):
    """Replace the factories so that the chain entries create the given fakes."""
    registry = {
        (Kind.LLM, "openai"): lambda *_: llm,
        (Kind.TTS, "openai"): lambda *_: tts,
        (Kind.STT, "openai"): lambda *_: stts[0],
        (Kind.STT, "local"): lambda *_: stts[1],
    }
    for key, factory in registry.items():
        monkeypatch.setitem(build.REGISTRY, key, factory)  # type: ignore[arg-type]


def chains(cfg):
    env = {"OPENAI_API_KEY": "k"}
    return {kind: resolve(kind, cfg.chain_for(kind), env) for kind in Kind}


def probe_settings():
    return Settings(
        language="tr",
        stt="openai:primary, local:backup",
        llm="openai:gpt",
        tts="openai:voice",
    )


async def test_every_provider_is_probed_and_speech_to_text_hears_the_probe_phrase(monkeypatch):
    cfg = probe_settings()
    tts = FakeTTS(frames=[silent_frame(0.5), silent_frame(0.5)])
    batch = FakeBatchSTT(TURKISH.probe_phrase)
    streaming = FakeStreamingSTT(TURKISH.probe_phrase)
    install(monkeypatch, llm=FakeLLM(), tts=tts, stts=(batch, streaming))

    probes = await run_live_probes(cfg, TURKISH, chains(cfg))

    assert [str(p.spec) for p in probes] == [
        "openai:gpt",
        "openai:voice",
        "openai:primary",
        "local:backup",
    ]
    assert all(p.ok for p in probes)
    assert tts.spoken == [TURKISH.probe_phrase]
    assert batch.heard_seconds == pytest.approx(1.0)
    assert len(streaming.stream_object.frames) == 2
    assert streaming.stream_object.ended
    assert streaming.stream_object.closed
    assert "100%" in probes[2].detail


async def test_speech_to_text_that_hears_the_wrong_words_fails(monkeypatch):
    cfg = probe_settings()
    deaf = FakeBatchSTT("completely different words")
    install(monkeypatch, llm=FakeLLM(), tts=FakeTTS(), stts=(deaf, FakeStreamingSTT("")))
    probes = await run_live_probes(cfg, TURKISH, chains(cfg))
    stt_probes = [p for p in probes if p.spec.kind is Kind.STT]
    assert [p.ok for p in stt_probes] == [False, False]
    assert primary_failed(probes, chains(cfg))


async def test_a_broken_voice_is_reported_once_and_speech_to_text_says_it_was_not_tested(
    monkeypatch,
):
    cfg = probe_settings()
    install(monkeypatch, llm=FakeLLM(), tts=FakeTTS(frames=[]), stts=(FakeBatchSTT(""), None))
    probes = await run_live_probes(cfg, TURKISH, chains(cfg))
    by_kind = {p.spec.kind: p for p in probes}
    assert by_kind[Kind.TTS].ok is False
    stt_probes = [p for p in probes if p.spec.kind is Kind.STT]
    assert all("not tested" in p.detail for p in stt_probes)


async def test_a_provider_that_raises_becomes_a_failed_probe_and_the_others_still_run(
    monkeypatch,
):
    class ExplodingLLM:
        def chat(self, *, chat_ctx):
            raise ConnectionError("no route to host")

    cfg = probe_settings()
    install(
        monkeypatch,
        llm=ExplodingLLM(),
        tts=FakeTTS(),
        stts=(FakeBatchSTT(TURKISH.probe_phrase), FakeBatchSTT(TURKISH.probe_phrase)),
    )
    probes = await run_live_probes(cfg, TURKISH, chains(cfg))
    llm_probe = probes[0]
    assert llm_probe.ok is False
    assert "ConnectionError: no route to host" in llm_probe.detail
    assert all(p.ok for p in probes[1:])


async def test_a_provider_that_cannot_be_created_is_a_failed_probe(monkeypatch):
    def broken(*_):
        raise ImportError("plugin missing")

    cfg = probe_settings()
    install(
        monkeypatch, llm=FakeLLM(), tts=FakeTTS(), stts=(FakeBatchSTT(TURKISH.probe_phrase),) * 2
    )
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "openai"), broken)  # type: ignore[arg-type]
    probes = await run_live_probes(cfg, TURKISH, chains(cfg))
    assert probes[0].ok is False
    assert "ImportError" in probes[0].detail


def test_only_a_failing_primary_makes_the_run_fail():
    cfg = probe_settings()
    resolutions = chains(cfg)
    primary, backup = resolutions[Kind.STT].usable
    llm_spec = resolutions[Kind.LLM].usable[0]
    ok = Probe(llm_spec, True, 1.0, "")
    assert primary_failed([ok, Probe(primary, False, None, "")], resolutions) is True
    assert primary_failed([ok, Probe(backup, False, None, "")], resolutions) is False


def test_a_probe_line_shows_its_timing_when_it_has_one():
    spec = ProviderSpec(Kind.LLM, "openai", "gpt")
    assert str(Probe(spec, True, 123.4, "answered").line()) == (
        "  ✓ LLM openai:gpt: first output 123 ms, answered"
    )
    assert str(Probe(spec, False, None, "boom").line()) == "  ✗ LLM openai:gpt: boom"


# ---------------------------------------------------------------------------- command line


async def test_run_reports_ready_and_returns_zero_when_nothing_fails(capsys):
    code = await run(Settings(), LIVEKIT, live=False)
    out = capsys.readouterr().out
    assert code == 0
    assert out.rstrip().endswith("Result: ready")


async def test_run_returns_one_and_says_not_ready_when_a_kind_has_no_provider(capsys):
    code = await run(Settings(), {}, live=False)
    out = capsys.readouterr().out
    assert code == 1
    assert out.rstrip().endswith("Result: NOT ready")


async def test_run_live_prints_the_probe_results(monkeypatch, capsys):
    cfg = probe_settings()
    install(
        monkeypatch,
        llm=FakeLLM(),
        tts=FakeTTS(),
        stts=(FakeBatchSTT(TURKISH.probe_phrase), FakeBatchSTT(TURKISH.probe_phrase)),
    )
    code = await run(
        cfg.with_overrides(local_stt_url=closed_port_url()),
        {**LIVEKIT, "OPENAI_API_KEY": "k"},
        live=True,
    )
    out = capsys.readouterr().out
    assert "Live probes" in out
    assert "STT openai:primary" in out
    assert "only a failover" in out  # the local backup is not running, which only warns
    assert code == 0


def test_main_reads_the_environment_and_returns_the_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "load_dotenv", lambda *_: None)
    for name, value in LIVEKIT.items():
        monkeypatch.setenv(name, value)
    assert doctor.main([]) == 0
    assert "Result: ready" in capsys.readouterr().out
    monkeypatch.delenv("LIVEKIT_API_KEY")
    assert doctor.main([]) == 1


class SlowLLM(FakeLLM):
    def chat(self, *, chat_ctx):
        stream = super().chat(chat_ctx=chat_ctx)

        class Delayed(_Context):
            async def __aenter__(self_inner):
                await asyncio.sleep(0.2)
                return self_inner

        return Delayed(stream._items)


async def test_probes_run_side_by_side_not_one_after_another(monkeypatch):
    cfg = Settings(
        language="tr", stt="openai:a", llm="openai:a, ollama:b, ollama:c", tts="openai:v"
    )
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "openai"), lambda *_: SlowLLM())  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "ollama"), lambda *_: SlowLLM())  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.TTS, "openai"), lambda *_: FakeTTS())  # type: ignore[arg-type]
    monkeypatch.setitem(
        build.REGISTRY, (Kind.STT, "openai"), lambda *_: FakeBatchSTT(TURKISH.probe_phrase)
    )  # type: ignore[arg-type]
    resolutions = {
        kind: resolve(kind, cfg.chain_for(kind), {"OPENAI_API_KEY": "k"}) for kind in Kind
    }
    started = time.perf_counter()
    probes = await run_live_probes(cfg, TURKISH, resolutions)
    elapsed = time.perf_counter() - started
    assert [str(p.spec) for p in probes][:3] == ["openai:a", "ollama:b", "ollama:c"]
    assert all(p.ok for p in probes)
    assert elapsed < 0.5  # three probes of 0.2 s each, in parallel


async def test_a_model_slower_than_livekits_five_second_limit_is_a_failure(monkeypatch):
    monkeypatch.setattr(doctor, "_LLM_FAILOVER_MS", 0.0)  # any answer counts as too slow
    spec = ProviderSpec(Kind.LLM, "openai", "x")
    probe = await doctor.probe_llm(spec, FakeLLM(), "hello")
    assert probe.ok is False
    assert "gives up on a model after 5 s" in probe.detail
