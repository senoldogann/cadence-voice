"""cadence-bench without a voice server: the manifest, the scoring math and the scorecard."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from cadence.bench import manifest as manifest_module
from cadence.bench.manifest import (
    BENCH_VERSION,
    KINDS,
    ManifestError,
    load_manifest,
    parse_manifest,
)
from cadence.bench.scoring import (
    METRIC_NAMES,
    METRICS,
    cell,
    count,
    percentile,
    score,
    scorecard_markdown,
    timing,
)

RAW: dict[str, Any] = json.loads(manifest_module.MANIFEST_PATH.read_text(encoding="utf-8"))


def broken(change: Any) -> dict[str, Any]:
    data = copy.deepcopy(RAW)
    change(data)
    return data


# --- the manifest ----------------------------------------------------------------------------


def test_the_shipped_manifest_loads_and_covers_every_metric_in_both_languages() -> None:
    manifest = load_manifest()
    assert manifest.version == BENCH_VERSION
    assert [language.code for language in manifest.languages] == ["tr", "en"]  # Turkish first
    for language in manifest.languages:
        kinds = {scene.kind for scene in language.scenes}
        assert kinds == set(KINDS), language.code
        pauses = {scene.pause_ms for scene in language.scenes if scene.kind == "midpause"}
        assert pauses == {600, 1000}
        expects = {
            line.expect for s in language.scenes if s.kind == "side_talk" for line in s.lines
        }
        assert expects == {"speak", "quiet"}
        assert language.work.seconds == 8
        noises = {scene.noise for scene in language.scenes if scene.kind == "noise"}
        assert noises == {"cough", "sneeze", "click", "keyboard", "knock"}
    tr, en = manifest.languages
    assert len(tr.scenes) == len(en.scenes)


def test_every_noise_kind_has_three_clips_with_a_checksum() -> None:
    manifest = load_manifest()
    for kind in ("cough", "sneeze", "click", "keyboard", "knock"):
        clips = manifest.noise_clips(kind)
        assert len(clips) == 3
        assert all(len(clip.sha256) == 64 for clip in clips)
    assert "CC BY-NC" in manifest.esc50_citation
    assert len(manifest.esc50_commit) == 40


def test_quick_is_a_turkish_subset_with_one_scene_per_kind() -> None:
    quick = load_manifest().select(quick=True)
    assert {scene.language for scene in quick} == {"tr"}
    assert {scene.kind for scene in quick} == set(KINDS)
    assert len(quick) == len(KINDS)


def test_select_by_language_and_by_id() -> None:
    manifest = load_manifest()
    english = manifest.select(languages=("en",))
    assert english
    assert all(scene.language == "en" for scene in english)
    assert [s.id for s in manifest.select(only=("en-work", "tr-barge-in"))] == [
        "tr-barge-in",
        "en-work",
    ]
    with pytest.raises(ManifestError, match="unknown scene"):
        manifest.select(only=("tr-nope",))
    with pytest.raises(ManifestError, match="no language"):
        manifest.select(languages=("de",))


def test_one_line_scenes_take_turns_on_their_lines() -> None:
    scene = next(s for s in load_manifest().select() if s.id == "tr-midpause-600")
    assert [scene.line_for(rep).text for rep in range(4)] == [
        scene.lines[0].text,
        scene.lines[1].text,
        scene.lines[2].text,
        scene.lines[0].text,
    ]


def first_scene(data: dict[str, Any]) -> dict[str, Any]:
    scene: dict[str, Any] = data["languages"][0]["scenes"][0]
    return scene


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(bench_version=99), "bench_version 99"),
        (lambda d: d.update(bench_version="1"), "must be a int"),
        (lambda d: first_scene(d).update(kind="dance"), "unknown kind"),
        (lambda d: first_scene(d).update(prompt=""), "needs a prompt"),
        (lambda d: first_scene(d).update(noise="thunder"), "no ESC-50 clip"),
        (lambda d: first_scene(d).update(id="xx-noise"), "starts with its language"),
        (
            lambda d: d["languages"][0]["scenes"].append(dict(first_scene(d))),
            "appears twice",
        ),
        (lambda d: d["languages"][0].update(copy="voice_de"), "copy must be one of"),
        (lambda d: d["esc50"]["clips"][0].update(sha256="abc"), "a bare file name and a sha256"),
        (lambda d: d["esc50"]["clips"][0].update(file="../x.wav"), "a bare file name"),
        (lambda d: d["languages"][0]["work"].pop("result"), "'result' must be a str"),
    ],
)
def test_a_broken_manifest_is_refused(change: Any, message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        parse_manifest(broken(change))


def scene_by_id(data: dict[str, Any], scene_id: str) -> dict[str, Any]:
    for language in data["languages"]:
        for scene in language["scenes"]:
            if scene["id"] == scene_id:
                scene_data: dict[str, Any] = scene
                return scene_data
    raise KeyError(scene_id)


def test_scene_rules_per_kind() -> None:
    def no_pause(d: dict[str, Any]) -> None:
        scene_by_id(d, "tr-midpause-600")["pause_ms"] = 0

    def pause_missing(d: dict[str, Any]) -> None:
        scene_by_id(d, "tr-midpause-600")["lines"] = [{"text": "Hiç durmadan konuşuyorum."}]

    def no_lines(d: dict[str, Any]) -> None:
        scene_by_id(d, "tr-side-talk")["lines"] = []

    def bad_expect(d: dict[str, Any]) -> None:
        scene_by_id(d, "tr-side-talk")["lines"][0]["expect"] = "maybe"

    for change, message in (
        (no_pause, "pause_ms > 0"),
        (pause_missing, "holds {pause}"),
        (no_lines, "needs lines"),
        (bad_expect, "expect must be"),
    ):
        with pytest.raises(ManifestError, match=message):
            parse_manifest(broken(change))


def test_unreadable_and_non_object_manifests(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="cannot read"):
        load_manifest(tmp_path / "missing.json")
    listed = tmp_path / "list.json"
    listed.write_text("[]")
    with pytest.raises(ManifestError, match="a JSON object"):
        load_manifest(listed)


# --- scoring ---------------------------------------------------------------------------------


def test_percentile_is_nearest_rank() -> None:
    assert percentile([5.0], 0.5) == 5.0
    assert percentile([5.0], 0.95) == 5.0
    assert percentile([1.0, 2.0], 0.5) == 1.0  # the lower of two
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert percentile(values, 0.5) == 10.0
    assert percentile(values, 0.95) == 19.0
    assert percentile(values, 1.0) == 20.0
    assert percentile(list(reversed(values)), 0.95) == 19.0  # order does not matter
    with pytest.raises(ValueError, match="no values"):
        percentile([], 0.5)


def test_timing_and_count_summaries() -> None:
    assert timing([]) == {"n": 0, "p50": None, "p95": None}
    assert timing([100.4, 200.6, 300.0]) == {"n": 3, "p50": 201, "p95": 300}
    assert count([True, False, True]) == {"n": 3, "count": 2}


def row(kind: str, arm: str = "on", **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "scene": f"tr-{kind}",
        "kind": kind,
        "language": "tr",
        "arm": arm,
        "rep": 0,
        "pause_ms": 0,
        "cut_in": None,
        "duck_ms": None,
        "resumed": None,
        "dead_air_ms": None,
        "tool_called": None,
        "lines": [],
        "turns": [],
        "error": None,
        "session_s": 10.0,
    }
    base.update(fields)
    return base


def turn(reply: float | None, sound: float | None) -> dict[str, Any]:
    return {"reply_ms": reply, "sound_ms": sound, "ack": False}


def test_score_counts_and_times_per_language_and_arm() -> None:
    rows = [
        row("noise", cut_in=True, held=False, turns=[turn(900, 220)]),
        row("noise", cut_in=False, held=True, turns=[turn(1100, 240)]),
        row("noise", error="no_reply"),  # left out of n
        row("midpause", pause_ms=600, cut_in=True),
        row("midpause", pause_ms=1000, cut_in=False, turns=[turn(1000, 1000)]),
        row("barge_in", duck_ms=150.0),
        row("barge_in", duck_ms=None),
        row("yield", resumed=True),
        row("yield", resumed=False),
        row("side_talk", lines=[
            {"expect": "speak", "answered": True},
            {"expect": "quiet", "answered": True},
            {"expect": "quiet", "answered": False},
            {"expect": "speak", "answered": False},
        ]),
        row("work", tool_called=True, dead_air_ms=3600.0, turns=[turn(4600, 4600)]),
        row("work", tool_called=False),
        row("noise", arm="off", cut_in=True, held=False),
    ]  # fmt: skip
    scores = score(rows)
    on, off = scores["tr"]["on"], scores["tr"]["off"]
    assert on["false_cut_in"] == {"n": 2, "count": 1}
    assert on["midpause_cut_in_600"] == {"n": 1, "count": 1}
    assert on["midpause_cut_in_1000"] == {"n": 1, "count": 0}
    assert on["barge_in_duck_ms"] == {"n": 1, "p50": 150, "p95": 150, "missed": 1}
    assert on["yield_resumed"] == {"n": 2, "count": 1}
    assert on["side_talk_answered"] == {"n": 2, "count": 1}
    assert on["agent_lines_unanswered"] == {"n": 2, "count": 1}
    assert on["dead_air_ms"] == {"n": 1, "p50": 3600, "p95": 3600, "tool_not_called": 1}
    # the task request's first sound is not a reply: 900, 1000, 1100 only
    assert on["reply_first_audio_ms"] == {"n": 3, "p50": 1000, "p95": 1100}
    assert on["listening_sound_ms"] == {"n": 3, "p50": 240, "p95": 1000}
    assert on["_errors"] == {"n": 1}
    assert off["false_cut_in"] == {"n": 1, "count": 1}
    assert on["noise_held"] == {"n": 2, "count": 1}
    assert off["noise_held"] == {"n": 0, "count": 0}  # Cadence on only: "n/a" off
    assert set(METRIC_NAMES) <= set(on)


def test_noise_held_is_n_a_for_runs_from_before_the_field() -> None:
    scores = score([row("noise", cut_in=False)])  # a row of the 2026-12-04 quick run: no "held"
    assert scores["tr"]["on"]["noise_held"] == {"n": 0, "count": 0}
    held = next(metric for metric in METRICS if metric.name == "noise_held")
    assert cell(held, scores["tr"]["on"]["noise_held"]) == "n/a"


def test_cells_say_n_and_what_went_missing() -> None:
    by_name = {metric.name: metric for metric in METRICS}
    assert cell(by_name["false_cut_in"], {"n": 3, "count": 1}) == "1/3"
    assert cell(by_name["false_cut_in"], {"n": 0, "count": 0}) == "n/a"
    assert cell(by_name["false_cut_in"], None) == "n/a"
    duck = {"n": 2, "p50": 150, "p95": 180, "missed": 1}
    assert cell(by_name["barge_in_duck_ms"], duck) == "150 / 180 ms (n=2), 1 missed"
    dead = {"n": 1, "p50": 3600, "p95": 3600, "tool_not_called": 2}
    assert cell(by_name["dead_air_ms"], dead).endswith("tool not called 2x")


def test_every_metric_says_whether_it_is_measured_or_simulated() -> None:
    for metric in METRICS:
        assert metric.how.startswith(("measured", "simulated"))
    assert next(m for m in METRICS if m.name == "listening_sound_ms").how.startswith("simulated")


def test_scorecard_markdown_has_the_run_and_a_row_per_metric() -> None:
    rows = [
        row("noise", cut_in=False),
        row("noise", arm="off", cut_in=True),
        row("noise", error="x"),
    ]
    report = {
        "bench_version": 1,
        "run": {
            "date": "2026-12-04",
            "model": "gemini-4-live",
            "machine": "test machine",
            "quick": True,
            "reps": 1,
            "sessions": 3,
            "minutes": 0.5,
            "scenes": ["tr-noise-cough"],
        },
        "scores": score(rows),
    }
    text = scorecard_markdown(report)
    assert "- Date: 2026-12-04" in text
    assert "`gemini-4-live`" in text
    assert "test machine" in text
    assert "quick, 1 repetition" in text
    assert "Sessions: 3, minutes of sessions: 0.5" in text
    assert "| False cut-in on noises | 1/1 | 0/1 |" in text
    assert "failed (left out): off 0, on 1" in text
    assert text.count("\n| ") == len(METRICS) + 1  # header + one row per metric
