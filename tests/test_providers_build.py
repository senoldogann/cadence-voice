"""Chains turned into real LiveKit objects (dummy keys; nothing here touches the network)."""

import pytest
from livekit.agents import inference, llm, stt, tts
from livekit.plugins import anthropic, cartesia, deepgram, openai, silero

from cadence.locales import ENGLISH, TURKISH
from cadence.providers import build
from cadence.providers.build import REGISTRY, ProviderError, build_pipeline
from cadence.providers.spec import VENDORS, Kind
from cadence.settings import Settings

LIVEKIT_ONLY = {
    "LIVEKIT_URL": "wss://project.livekit.cloud",
    "LIVEKIT_API_KEY": "key",
    "LIVEKIT_API_SECRET": "s" * 32,
}
EVERY_KEY = {
    **LIVEKIT_ONLY,
    "DEEPGRAM_API_KEY": "dg",
    "CARTESIA_API_KEY": "ca",
    "ANTHROPIC_API_KEY": "an",
    "OPENAI_API_KEY": "oa",
}


@pytest.fixture(scope="module")
def vad():
    return silero.VAD.load()


@pytest.fixture
def export(monkeypatch):
    """Plugins read their keys from the process environment; resolution reads the mapping."""

    def apply(env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return env

    return apply


def test_preload_imports_only_the_plugins_the_usable_chains_need(monkeypatch):
    imported = []
    monkeypatch.setattr(build.importlib, "import_module", imported.append)
    env = {**LIVEKIT_ONLY, "DEEPGRAM_API_KEY": "d", "ANTHROPIC_API_KEY": "a"}
    loaded = build.preload_plugins(Settings(), env)
    assert sorted(imported) == ["livekit.plugins.anthropic", "livekit.plugins.deepgram"]
    assert sorted(loaded) == sorted(imported)  # LiveKit Inference needs no plugin


def test_preload_maps_local_servers_to_the_openai_plugin(monkeypatch):
    imported = []
    monkeypatch.setattr(build.importlib, "import_module", imported.append)
    build.preload_plugins(Settings(profile="local"), {})
    assert set(imported) == {"livekit.plugins.openai"}


def test_a_plugin_that_cannot_be_imported_is_logged_and_does_not_stop_start_up(monkeypatch, caplog):
    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(build.importlib, "import_module", missing)
    with caplog.at_level("WARNING", logger="cadence.providers"):
        assert build.preload_plugins(Settings(profile="local"), {}) == []
    assert "livekit.plugins.openai is not installed" in caplog.text


def test_every_vendor_of_every_kind_has_a_factory():
    wanted = {(kind, vendor) for kind, vendors in VENDORS.items() for vendor in vendors}
    assert wanted == set(REGISTRY)


def test_one_key_is_enough_to_run_a_call(vad, export):
    env = export(LIVEKIT_ONLY)
    pipeline = build_pipeline(Settings(), TURKISH, vad, env)
    assert isinstance(pipeline.stt, inference.STT)
    assert isinstance(pipeline.llm, inference.LLM)
    assert isinstance(pipeline.tts, inference.TTS)
    assert pipeline.summary() == (
        "stt=inference:deepgram/nova-3 | llm=inference:openai/gpt-4.1-mini "
        "| tts=inference:cartesia/sonic-3"
    )


def test_more_keys_add_failover_in_chain_order(vad, export):
    env = export(EVERY_KEY)
    pipeline = build_pipeline(Settings(), TURKISH, vad, env)
    assert isinstance(pipeline.stt, stt.FallbackAdapter)
    assert isinstance(pipeline.llm, llm.FallbackAdapter)
    assert isinstance(pipeline.tts, tts.FallbackAdapter)
    assert [str(spec) for spec in pipeline.chains[Kind.STT]] == [
        "deepgram:nova-3",
        "inference:deepgram/nova-3",
    ]
    assert [str(spec) for spec in pipeline.chains[Kind.LLM]] == [
        "inference:openai/gpt-4.1-mini",
        "anthropic:claude-haiku-5-5",
        "openai:gpt-4.1-mini",
    ]
    assert [str(spec) for spec in pipeline.chains[Kind.TTS]] == [
        "cartesia:sonic-3",
        "inference:cartesia/sonic-3",
    ]


def test_each_vendor_builds_its_own_plugin(vad, export):
    env = export(EVERY_KEY)
    cfg = Settings(
        stt="deepgram:nova-3",
        llm="anthropic:claude-haiku-5-5",
        tts="cartesia:sonic-3",
    )
    pipeline = build_pipeline(cfg, TURKISH, vad, env)
    assert isinstance(pipeline.stt, deepgram.STT)
    assert isinstance(pipeline.llm, anthropic.LLM)
    assert isinstance(pipeline.tts, cartesia.TTS)

    cfg = Settings(
        stt="openai:gpt-4o-mini-transcribe", llm="openai:gpt-4.1-mini", tts="openai:tts-1"
    )
    pipeline = build_pipeline(cfg, TURKISH, vad, env)
    assert isinstance(pipeline.stt, openai.STT)
    assert isinstance(pipeline.llm, openai.LLM)
    assert isinstance(pipeline.tts, openai.TTS)


def test_the_local_profile_needs_no_keys_at_all(vad):
    pipeline = build_pipeline(Settings(profile="local"), TURKISH, vad, {})
    assert isinstance(pipeline.stt, openai.STT)
    assert isinstance(pipeline.llm, openai.LLM)
    assert isinstance(pipeline.tts, openai.TTS)


def test_local_servers_are_reached_at_the_configured_urls(vad):
    cfg = Settings(
        profile="local",
        local_stt_url="http://stt.internal:9000/v1",
        local_tts_url="http://tts.internal:9001/v1",
        ollama_url="http://llm.internal:9002/v1",
    )
    pipeline = build_pipeline(cfg, TURKISH, vad, {})
    assert str(pipeline.stt._client.base_url).startswith("http://stt.internal:9000/v1")
    assert str(pipeline.tts._client.base_url).startswith("http://tts.internal:9001/v1")
    assert str(pipeline.llm._client.base_url).startswith("http://llm.internal:9002/v1")


def test_without_any_credential_the_error_names_what_to_set(vad):
    with pytest.raises(ProviderError) as error:
        build_pipeline(Settings(), TURKISH, vad, {})
    message = str(error.value)
    assert "stt" in message
    assert "DEEPGRAM_API_KEY" in message
    assert "LIVEKIT_INFERENCE_API_KEY" in message


def test_a_provider_that_cannot_be_created_is_left_out_not_fatal(vad, export, monkeypatch, caplog):
    env = export(EVERY_KEY)

    def broken(spec, cfg, locale):
        raise ImportError("the plugin is not installed")

    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "anthropic"), broken)  # type: ignore[arg-type]
    with caplog.at_level("WARNING", logger="cadence.providers"):
        pipeline = build_pipeline(Settings(), TURKISH, vad, env)
    assert [str(spec) for spec in pipeline.chains[Kind.LLM]] == [
        "inference:openai/gpt-4.1-mini",
        "openai:gpt-4.1-mini",
    ]
    assert "anthropic:claude-haiku-5-5 could not be created" in caplog.text


def test_when_every_provider_fails_the_reasons_are_reported(vad, export, monkeypatch):
    env = export(LIVEKIT_ONLY)

    def broken(spec, cfg, locale):
        raise ValueError("bad option")

    monkeypatch.setitem(build.REGISTRY, (Kind.TTS, "inference"), broken)  # type: ignore[arg-type]
    with pytest.raises(ProviderError, match="inference:cartesia/sonic-3: ValueError: bad option"):
        build_pipeline(Settings(), TURKISH, vad, env)


@pytest.mark.parametrize(
    ("locale", "timestamps"),
    [(TURKISH, False), (ENGLISH, True)],
    ids=lambda x: getattr(x, "code", x),
)
def test_word_timestamps_are_requested_only_where_cartesia_has_them(locale, timestamps):
    assert build._has_word_timestamps("sonic-3", locale.code) is timestamps


def test_the_configured_voice_reaches_cartesia(vad, export):
    env = export(EVERY_KEY)
    cfg = Settings(tts="cartesia:sonic-3", tts_voice="a167e0f3-df7e-4d52-a9c3-f949145efdab")
    pipeline = build_pipeline(cfg, TURKISH, vad, env)
    assert pipeline.tts._opts.voice == "a167e0f3-df7e-4d52-a9c3-f949145efdab"


def test_the_clip_cache_key_changes_with_voice_language_and_chain(vad, export):
    env = export(EVERY_KEY)
    pipeline = build_pipeline(Settings(), TURKISH, vad, env)
    keys = {
        pipeline.voice_key("", "tr"),
        pipeline.voice_key("voice-a", "tr"),
        pipeline.voice_key("", "en"),
    }
    assert len(keys) == 3
    assert "cartesia:sonic-3>inference:cartesia/sonic-3" in pipeline.voice_key("", "tr")
