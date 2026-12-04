"""Provider chains as pure data: parsing, credentials, failover order, profiles."""

from pathlib import Path

import pytest

from cadence.providers.spec import (
    CREDENTIALS,
    PROFILES,
    VENDORS,
    Kind,
    ProviderSpec,
    chain_text,
    parse_chain,
    parse_spec,
    resolve,
)
from cadence.settings import Settings

CLOUD = {
    "LIVEKIT_URL": "wss://project.livekit.cloud",
    "LIVEKIT_API_KEY": "k",
    "LIVEKIT_API_SECRET": "s",
}


@pytest.mark.parametrize(
    ("text", "vendor", "model"),
    [
        ("deepgram:nova-3", "deepgram", "nova-3"),
        ("  Deepgram : nova-3 ", "deepgram", "nova-3"),
        ("inference:deepgram/nova-3", "inference", "deepgram/nova-3"),
    ],
)
def test_a_spec_splits_at_the_first_colon_only(text, vendor, model):
    spec = parse_spec(Kind.STT, text)
    assert (spec.vendor, spec.model) == (vendor, model)


def test_a_model_may_contain_colons():
    spec = parse_spec(Kind.LLM, "ollama:qwen3:8b")
    assert (spec.vendor, spec.model) == ("ollama", "qwen3:8b")
    assert str(spec) == "ollama:qwen3:8b"


@pytest.mark.parametrize("text", ["", "nova-3", "deepgram:", ":nova-3", "  :  "])
def test_a_spec_needs_a_vendor_and_a_model(text):
    with pytest.raises(ValueError, match="vendor:model"):
        parse_spec(Kind.STT, text)


def test_a_vendor_must_exist_for_that_kind():
    with pytest.raises(ValueError, match="unknown llm vendor 'deepgram'"):
        parse_spec(Kind.LLM, "deepgram:nova-3")


def test_a_chain_keeps_its_order_and_ignores_empty_entries():
    chain = parse_chain(Kind.STT, "deepgram:nova-3, , inference:deepgram/nova-3,")
    assert [str(spec) for spec in chain] == ["deepgram:nova-3", "inference:deepgram/nova-3"]


@pytest.mark.parametrize("text", ["", " , ,"])
def test_an_empty_chain_is_an_error(text):
    with pytest.raises(ValueError, match="empty"):
        parse_chain(Kind.TTS, text)


def test_the_same_provider_twice_is_an_error():
    with pytest.raises(ValueError, match="twice"):
        parse_chain(Kind.LLM, "openai:gpt-4.1-mini, openai:gpt-4.1-mini")


def test_every_vendor_has_a_credentials_entry():
    named = {vendor for vendors in VENDORS.values() for vendor in vendors}
    assert named <= set(CREDENTIALS)


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_every_profile_chain_parses_and_names_known_vendors(profile):
    for kind in Kind:
        assert parse_chain(kind, PROFILES[profile][kind])


def test_blank_or_missing_variables_count_as_missing():
    spec = ProviderSpec(Kind.STT, "deepgram", "nova-3")
    assert spec.missing_credentials({}) == ("DEEPGRAM_API_KEY",)
    assert spec.missing_credentials({"DEEPGRAM_API_KEY": "   "}) == ("DEEPGRAM_API_KEY",)
    assert spec.missing_credentials({"DEEPGRAM_API_KEY": "k"}) == ()


def test_an_entry_without_credentials_is_skipped_and_the_rest_keep_their_order():
    resolution = resolve(Kind.STT, "deepgram:nova-3, inference:deepgram/nova-3", CLOUD)
    assert [str(spec) for spec in resolution.usable] == ["inference:deepgram/nova-3"]
    assert [str(item.spec) for item in resolution.skipped] == ["deepgram:nova-3"]
    assert resolution.skipped[0].missing == ("DEEPGRAM_API_KEY",)
    assert resolution.primary == resolution.usable[0]
    assert not resolution.has_failover


def test_each_added_key_becomes_failover_instead_of_a_requirement():
    chain = "deepgram:nova-3, inference:deepgram/nova-3"
    one = resolve(Kind.STT, chain, CLOUD)
    two = resolve(Kind.STT, chain, {**CLOUD, "DEEPGRAM_API_KEY": "d"})
    assert one.has_failover is False
    assert [str(spec) for spec in two.usable] == ["deepgram:nova-3", "inference:deepgram/nova-3"]
    assert two.has_failover is True


def test_local_vendors_need_no_credentials():
    resolution = resolve(Kind.LLM, "ollama:qwen3:8b", {})
    assert resolution.primary is not None
    assert resolution.skipped == ()


def test_a_chain_with_nothing_usable_names_the_variables_that_would_fix_it():
    resolution = resolve(Kind.LLM, "anthropic:claude-haiku-5-5, openai:gpt-4.1-mini", {})
    assert resolution.primary is None
    message = resolution.describe_shortfall()
    assert "ANTHROPIC_API_KEY" in message
    assert "OPENAI_API_KEY" in message


def test_the_explicit_chain_wins_over_the_profile():
    assert chain_text(Kind.TTS, "openai:tts-1", "cloud") == "openai:tts-1"
    assert chain_text(Kind.TTS, "  ", "cloud") == PROFILES["cloud"][Kind.TTS]


def test_settings_resolve_chains_through_the_profile():
    assert Settings().chain_for(Kind.STT) == PROFILES["cloud"][Kind.STT]
    assert Settings(profile="local").chain_for(Kind.LLM) == PROFILES["local"][Kind.LLM]
    assert Settings(llm="openai:gpt-4.1-mini").chain_for(Kind.LLM) == "openai:gpt-4.1-mini"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"profile": "mainframe"}, "profile must be one of"),
        ({"stt": "deepgram"}, "vendor:model"),
        ({"llm": "deepgram:nova-3"}, "unknown llm vendor"),
        ({"tts": "openai:a, openai:a"}, "twice"),
        ({"local_stt_url": "localhost:8000"}, "local_stt_url must start with http"),
        ({"ollama_url": ""}, "ollama_url must start with http"),
    ],
)
def test_settings_reject_typos_at_start_up(overrides, message):
    with pytest.raises(ValueError, match=message):
        Settings(**overrides)


def test_chains_can_be_set_from_the_environment():
    cfg = Settings.from_env(
        {"CADENCE_PROFILE": "local", "CADENCE_LLM": "ollama:gemma3:4b", "CADENCE_STT": ""}
    )
    assert cfg.profile == "local"
    assert cfg.chain_for(Kind.LLM) == "ollama:gemma3:4b"
    assert cfg.chain_for(Kind.STT) == PROFILES["local"][Kind.STT]


def inference(env):
    return ProviderSpec(Kind.LLM, "inference", "openai/gpt-4.1-mini").missing_credentials(env)


def test_the_cloud_project_key_pays_for_inference_when_the_call_runs_on_livekit_cloud():
    assert inference(CLOUD) == ()


def test_the_project_key_of_a_self_hosted_server_is_not_an_inference_key():
    local = {**CLOUD, "LIVEKIT_URL": "ws://127.0.0.1:7880", "LIVEKIT_API_KEY": "devkey"}
    assert inference(local) == ("LIVEKIT_INFERENCE_API_KEY", "LIVEKIT_INFERENCE_API_SECRET")


def test_an_explicit_inference_key_works_with_any_server():
    local = {
        "LIVEKIT_URL": "ws://127.0.0.1:7880",
        "LIVEKIT_INFERENCE_API_KEY": "k",
        "LIVEKIT_INFERENCE_API_SECRET": "s",
    }
    assert inference(local) == ()


@pytest.mark.parametrize("url", ["", "not a url", "wss://livekit.cloud.evil.example"])
def test_only_a_livekit_cloud_host_counts_as_cloud(url):
    assert inference({**CLOUD, "LIVEKIT_URL": url}) != ()


def test_the_model_download_script_fetches_the_models_of_the_local_profile():
    script = (Path(__file__).parent.parent / "deploy/local/pull_models.sh").read_text()
    for kind in (Kind.STT, Kind.TTS):
        (spec,) = parse_chain(kind, PROFILES["local"][kind])
        assert spec.model in script
