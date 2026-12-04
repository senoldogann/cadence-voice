import pytest

from cadence.settings import Settings


def test_defaults_are_valid():
    assert Settings().language == "tr"


def test_env_overrides_are_typed():
    env = {
        "CADENCE_BACKCHANNEL_COOLDOWN_S": "9.5",
        "CADENCE_BACKCHANNEL_ENABLED": "off",
        "CADENCE_LATENCY_BUDGET_MS": "500",
        "CADENCE_LANGUAGE": "en",
    }
    s = Settings.from_env(env)
    assert s.backchannel_cooldown_s == 9.5
    assert s.backchannel_enabled is False
    assert s.latency_budget_ms == 500
    assert s.language == "en"


def test_variables_without_the_prefix_are_ignored():
    assert Settings.from_env({"PATH": "/usr/bin", "LANGUAGE": "de"}) == Settings()


def test_unknown_cadence_variable_is_rejected_as_a_typo_guard():
    with pytest.raises(ValueError, match="unknown setting"):
        Settings.from_env({"CADENCE_BACKCHANEL_ENABLED": "true"})


@pytest.mark.parametrize(
    ("name", "raw"),
    [("CADENCE_BACKCHANNEL_ENABLED", "maybe"), ("CADENCE_LATENCY_BUDGET_MS", "fast")],
)
def test_unparseable_values_name_the_variable(name, raw):
    with pytest.raises(ValueError, match=name):
        Settings.from_env({name: raw})


@pytest.mark.parametrize(
    "overrides",
    [
        {"endpoint_min_delay_s": 3.0, "endpoint_max_delay_s": 1.0},
        {"backchannel_volume": 0},
        {"backchannel_volume": 1.5},
        {"latency_window": 0},
        {"interruption_mode": "magic"},
        {"turn_detector_version": "v9"},
        {"takeover_after_s": 0},
        {"language": "  "},
    ],
)
def test_invalid_values_are_rejected(overrides):
    with pytest.raises(ValueError, match="invalid setting"):
        Settings().with_overrides(**overrides)


def test_with_overrides_returns_a_copy_and_rejects_unknown_names():
    base = Settings()
    changed = base.with_overrides(resume_min_chars=10)
    assert changed.resume_min_chars == 10
    assert base.resume_min_chars == 25
    with pytest.raises(ValueError, match="unknown settings"):
        base.with_overrides(nope=1)


def test_turn_detector_is_pinned_to_the_local_model_by_default():
    # The auto choice differs between `dev` and `start`; a pinned default keeps them identical.
    assert Settings().turn_detector_version == "v1-mini"
