"""Every replay scenario is a test, and the scenario files must match their generator."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

from cadence import simulation
from cadence.events import UserSpeechEnded, UserSpeechStarted
from cadence.pace import Pace
from cadence.recorder import SessionRecorder

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = simulation.load_scenarios(ROOT / "scenarios")


def test_scenarios_are_present():
    assert len(SCENARIOS) >= 35
    assert {s.locale for s in SCENARIOS} == {"tr", "en"}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_scenario_passes(scenario):
    result = simulation.evaluate(scenario)
    assert result.failures == []


def _declared_reasons() -> set[str]:
    """Every reason string the code can produce, found in the syntax tree (not by regex)."""
    reasons: set[str] = set()
    policy_tree = ast.parse((ROOT / "src/cadence/policy.py").read_text(encoding="utf-8"))
    for node in ast.walk(policy_tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") in {
            "Decision",
            "Verdict",
            "ResumeDecision",
        }:
            reason = node.args[1] if len(node.args) > 1 else None
            if isinstance(reason, ast.Constant) and isinstance(reason.value, str):
                reasons.add(reason.value)
    coordinator_tree = ast.parse((ROOT / "src/cadence/coordinator.py").read_text(encoding="utf-8"))
    for node in ast.walk(coordinator_tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "_trace":
            reason = node.args[2] if len(node.args) > 2 else None
            if isinstance(reason, ast.Constant) and isinstance(reason.value, str):
                reasons.add(reason.value)
    return reasons | {pace.value for pace in Pace}  # decide_pace_change announces the class itself


def test_every_decision_reason_is_pinned_by_at_least_one_scenario():
    """REVIEW.md rule 4: a reason that no scenario asserts is a behavior nobody protects."""
    declared = _declared_reasons()
    asserted = {reason for s in SCENARIOS for reason in s.expect.get("reasons", {})}
    assert declared - asserted == set(), "reasons without a scenario"
    # guards the extraction itself: these come from every call shape the policy uses
    assert {"clause_boundary", "negative_cue", "slow_replies", "resume", "user_quiet"} <= declared


def test_scenario_files_match_their_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_scenarios", ROOT / "tools/generate_scenarios.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for definition in module.SCENARIOS:
        on_disk = (ROOT / "scenarios" / f"{definition['name']}.json").read_text(encoding="utf-8")
        assert on_disk == module._format(definition), definition["name"]
    assert len(module.SCENARIOS) == len(list((ROOT / "scenarios").glob("*.json")))


def test_a_failing_expectation_is_reported_with_numbers():
    scenario = simulation.Scenario(
        name="x",
        description="",
        locale="tr",
        seed=0,
        settings={},
        events=[UserSpeechStarted(0.0), UserSpeechEnded(1.0)],
        expect={"counts": {"backchannel": 2}, "functions": ["continue"], "notes": ["resume"]},
    )
    failures = simulation.evaluate(scenario).failures
    assert any("count[backchannel] = 0" in f for f in failures)
    assert any("backchannel functions []" in f for f in failures)
    assert any("context notes []" in f for f in failures)


def test_user_speaking_time_is_summed_over_segments():
    outcome = simulation.run(
        [
            UserSpeechStarted(0.0),
            UserSpeechEnded(2.0),
            UserSpeechStarted(5.0),
            UserSpeechEnded(6.5),
        ],
        locale="en",
        seed=0,
    )
    assert outcome.user_speaking_s == pytest.approx(3.5)


def test_cli_runs_the_directory_and_reports_failures(tmp_path, capsys):
    assert simulation.main([str(ROOT / "scenarios")]) == 0
    assert "scenarios passed" in capsys.readouterr().out

    broken = tmp_path / "broken.json"
    broken.write_text(
        json.dumps(
            {
                "name": "broken",
                "locale": "en",
                "events": [{"type": "user_speech_started", "t": 0}],
                "expect": {"counts": {"backchannel": 3}},
            }
        )
    )
    assert simulation.main([str(tmp_path)]) == 1
    assert "count[backchannel] = 0, expected 3" in capsys.readouterr().out
    assert simulation.main([str(tmp_path / "empty")]) == 2


def test_cli_json_output_is_machine_readable(capsys):
    assert simulation.main([str(ROOT / "scenarios"), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == len(SCENARIOS)
    assert all(row["passed"] and row["failures"] == [] for row in rows)


def test_cli_replays_a_recorded_session(tmp_path, capsys):
    recording = tmp_path / "session.jsonl"
    recorder = SessionRecorder(recording)
    for event in simulation.load_scenarios(ROOT / "scenarios")[0].events:
        recorder(event, [])
    recorder.close()
    assert simulation.main(["--replay", str(recording), "--locale", "tr"]) == 0
    assert "actions over" in capsys.readouterr().out


def test_missing_keys_in_a_scenario_file_are_named(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"events": []}))
    with pytest.raises(ValueError, match="missing key"):
        simulation.load_scenario(path)
