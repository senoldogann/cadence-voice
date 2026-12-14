"""The local arm of cadence-bench: the arguments, the server it builds, the scenes it is not asked
and how the scorecard says so. No model is loaded and no key is read."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from cadence.bench import arms, cli, serve
from cadence.bench.manifest import Work
from cadence.bench.scoring import ARM_TITLES, METRICS, score, scorecard_markdown
from cadence.locales import voice_en, voice_tr
from cadence.voice import VoiceAgent
from test_bench_runs import FAST, make_manifest
from test_bench_runs import servers as servers  # fixture: scripted voice servers per arm


def test_arms_accepts_local_and_refuses_an_unknown_arm() -> None:
    assert cli.parse_args(["--arms", "local"]).arms == ["local"]
    assert cli.parse_args(["--arms", "off, on ,local"]).arms == ["off", "on", "local"]
    assert cli.parse_args([]).arms == ["off", "on"]  # the default is unchanged
    assert serve.ARMS == ("on", "off", "local")
    with pytest.raises(SystemExit):
        cli.parse_args(["--arms", "on,maybe"])


def test_a_local_only_run_needs_no_key_and_a_mixed_run_does() -> None:
    assert not arms.needs_gemini_key(["local"], {})
    assert arms.needs_gemini_key(["on", "local"], {})
    assert arms.needs_gemini_key(["off", "on"], {"on": "http://127.0.0.1:1"})
    assert not arms.needs_gemini_key(["off", "on"], {"on": "u", "off": "v"})
    assert not arms.needs_gemini_key(["local", "on"], {"on": "u"})  # the key is the server's


def test_the_report_is_named_for_what_ran() -> None:
    assert arms.model_label(["local"], "gemini-x") == "local"
    assert arms.model_label(["off", "on"], "gemini-x") == "gemini-x"
    assert arms.model_label(["off", "on", "local"], "gemini-x") == "gemini-x+local"
    assert arms.model_label(["local", "on"], "gemini-x") == "gemini-x+local"


def test_the_local_arm_serves_the_voice_agent_local_with_the_manifests_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made: list[Any] = []
    real = VoiceAgent.local

    def spy(copy: Any, **kwargs: Any) -> Any:
        made.append((copy, kwargs))
        return real(copy, **kwargs)

    monkeypatch.setattr(VoiceAgent, "local", spy)
    for copy in (voice_tr.COPY, voice_en.COPY):
        app = serve.build_arm_app("local", copy, Work(0.01, (), "r"))
        assert any(r.resource and r.resource.canonical == "/ws" for r in app.router.routes())
        assert made[-1] == (copy, {})  # the copy alone: no work handler, no Gemini model
    assert len(made) == 2


def test_work_scenes_are_not_asked_of_the_local_arm(tmp_path: Path) -> None:
    manifest, _ = make_manifest(tmp_path)
    scenes = manifest.select()
    work = [s.id for s in scenes if s.kind == "work"]
    assert work == ["tr-work", "en-work"]
    assert not arms.measures("local", "work")
    assert arms.measures("on", "work")
    assert arms.measures("off", "work")
    assert arms.measures("local", "noise")
    assert [s.id for s in arms.scenes_for("local", scenes) if s.kind == "work"] == []
    assert len(arms.scenes_for("on", scenes)) == len(scenes)
    assert arms.not_measured(["off", "on", "local"], scenes) == {"local": work}


async def run_cli(argv: list[str], tmp_path: Path, urls: dict[str, str]) -> dict[str, Any]:
    """``cli.main`` with the arm servers swapped for scripted ones; the report it wrote."""
    started: list[str] = []

    @contextlib.contextmanager
    def fake_arm_server(arm: str, language: str, *_: Any) -> Iterator[str]:
        started.append(arm)
        yield urls[arm]

    manifest, sounds = make_manifest(tmp_path)
    patch = pytest.MonkeyPatch()
    patch.setattr(cli, "load_manifest", lambda: manifest)
    patch.setattr(cli, "SoundBank", lambda _: sounds)
    patch.setattr(cli, "Timing", lambda: FAST)
    patch.setattr(cli, "machine", lambda: "test machine")
    patch.setattr(cli, "wait_for_quiet_machine", lambda: None)
    patch.setattr(cli, "arm_server", fake_arm_server)
    try:
        code = await asyncio.to_thread(
            cli.main,
            [*argv, "--out", str(tmp_path / "out"), "--recordings", str(tmp_path / "rec")],
        )
    finally:
        patch.undo()
    assert code == 0
    (json_path,) = (tmp_path / "out").glob("*.json")
    report: dict[str, Any] = json.loads(json_path.read_text())
    report["_files"] = [json_path.name, json_path.with_suffix(".md").read_text()]
    report["_started"] = started
    return report


@pytest.fixture
def no_key(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every way the bench could ask for the key or read a .env fails the test."""
    asked: list[str] = []

    def ensure_gemini_key() -> None:
        asked.append("key")

    monkeypatch.setattr("cadence.local.keys.ensure_gemini_key", ensure_gemini_key)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: asked.append("dotenv"))
    return asked


async def test_a_local_only_run_skips_the_work_scene_and_never_asks_for_the_key(
    servers: dict[str, str], tmp_path: Path, no_key: list[str]
) -> None:
    report = await run_cli(
        ["--arms", "local", "--only", "tr-noise-cough", "--only", "tr-work", "--reps", "1"],
        tmp_path,
        {"local": servers["on"]},
    )
    assert no_key == []
    name, md = report["_files"]
    assert name.endswith("-local.json")  # never claims gemini-4-live
    assert report["run"]["model"] == "local"
    assert report["run"]["arms"] == ["local"]
    assert report["run"]["scenes"] == ["tr-noise-cough"]  # tr-work was never played
    assert report["run"]["not_measured"] == {"local": ["tr-work"]}  # selected, never played
    assert {r["scene"] for r in report["results"]} == {"tr-noise-cough"}
    assert set(report["scores"]["tr"]) == {"local"}
    assert "- Model: `local`" in md
    assert "Cadence off" not in md.split("## tr")[1].split("| Metric")[0]


async def test_a_local_run_that_selects_no_work_scene_carries_no_not_measured_note(
    servers: dict[str, str], tmp_path: Path, no_key: list[str]
) -> None:
    report = await run_cli(
        ["--arms", "local", "--only", "tr-noise-cough", "--reps", "1"],
        tmp_path,
        {"local": servers["on"]},
    )
    name, md = report["_files"]
    assert name.endswith("-local.json")
    assert report["run"]["not_measured"] == {}
    assert "is not measured on the `work` scenes" not in md


async def test_a_mixed_run_asks_for_the_key_and_marks_the_work_row_not_measured(
    servers: dict[str, str], tmp_path: Path, no_key: list[str]
) -> None:
    report = await run_cli(
        ["--arms", "off,on,local", "--only", "tr-noise-cough", "--only", "tr-work", "--reps", "1"],
        tmp_path,
        {"off": servers["off"], "on": servers["on"], "local": servers["on"]},
    )
    assert no_key == ["dotenv", "key"]
    name, md = report["_files"]
    assert name.endswith("-gemini-4-live+local.json")
    assert report["run"]["scenes"] == ["tr-noise-cough", "tr-work"]
    assert report["run"]["not_measured"] == {"local": ["tr-work"]}
    played = {(r["arm"], r["scene"]) for r in report["results"]}
    assert ("on", "tr-work") in played
    assert ("off", "tr-work") in played
    assert ("local", "tr-work") not in played
    assert ("local", "tr-noise-cough") in played
    assert "| Metric | Cadence off | Cadence on | Cadence local | How |" in md
    longest = next(line for line in md.splitlines() if line.startswith("| Longest silence"))
    assert longest.split(" | ")[3] == "not measured"
    assert "Cadence local is not measured on the `work` scenes" in md
    assert "no tool handler" in md


async def test_a_run_that_only_selects_work_scenes_has_nothing_for_the_local_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest, _ = make_manifest(tmp_path)
    patch = pytest.MonkeyPatch()
    patch.setattr(cli, "load_manifest", lambda: manifest)
    try:
        code = cli.main(["--arms", "local", "--only", "tr-work", "--only", "en-work"])
    finally:
        patch.undo()
    assert code == 2
    assert "not measured on the local arm" in capsys.readouterr().err


def report_of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "bench_version": 1,
        "run": {
            "date": "2026-12-14",
            "model": "gemini-4-live+local",
            "machine": "m",
            "quick": True,
            "reps": 1,
            "sessions": len(rows),
            "minutes": 1.0,
            "scenes": ["tr-noise-cough"],
        },
        "scores": score(rows),
    }


def noise_row(arm: str, cut_in: bool) -> dict[str, Any]:
    return {
        "scene": "tr-noise-cough", "kind": "noise", "language": "tr", "arm": arm, "rep": 0,
        "pause_ms": 0, "cut_in": cut_in, "held": False, "duck_ms": None, "resumed": None,
        "dead_air_ms": None, "tool_called": None, "lines": [], "turns": [], "error": None,
        "session_s": 5.0,
    }  # fmt: skip


def test_the_scorecard_renders_three_arms_and_two_in_the_usual_order() -> None:
    three = scorecard_markdown(
        report_of([noise_row("local", True), noise_row("on", False), noise_row("off", True)])
    )
    assert list(ARM_TITLES) == ["off", "on", "local"]
    assert "| Metric | Cadence off | Cadence on | Cadence local | How |" in three
    assert "| False cut-in on noises | 1/1 | 0/1 | 1/1 |" in three
    assert three.count("\n| ") == len(METRICS) + 1

    two = scorecard_markdown(report_of([noise_row("on", False), noise_row("off", True)]))
    assert "| Metric | Cadence off | Cadence on | How |" in two
    assert "| False cut-in on noises | 1/1 | 0/1 |" in two
    assert "Cadence local" not in two
    assert "not measured" not in two

    only_local = scorecard_markdown(report_of([noise_row("local", False)]))
    assert "| Metric | Cadence local | How |" in only_local
    assert "Cadence off is the same model" not in only_local


def test_the_noise_held_metric_counts_the_local_arms_gate_too() -> None:
    held = noise_row("local", False) | {"held": True}
    assert score([held])["tr"]["local"]["noise_held"] == {"n": 1, "count": 1}


def test_start_timeouts_cover_every_arm_and_the_local_one_is_longer() -> None:
    assert set(arms.START_TIMEOUT_S) == set(serve.ARMS)
    assert arms.START_TIMEOUT_S["local"] > arms.START_TIMEOUT_S["on"]
