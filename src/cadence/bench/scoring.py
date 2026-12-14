"""From scene results to a scorecard: p50/p95 of times, counts out of n, Markdown and JSON.

Pure: no clock, no files. ``cadence.bench.cli`` adds the date, the machine and the usage.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .arms import ARM_TITLES, UNMEASURED, measures


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    title: str
    unit: str  # "ms" (p50/p95) or "count" (k of n)
    how: str  # "measured" or "simulated", with what that means here
    lower_is_better: bool = True
    scene_kind: str = ""  # the scene kind this metric comes from, when only that kind feeds it


METRICS: tuple[Metric, ...] = (
    Metric("false_cut_in", "False cut-in on noises", "count", "measured: `stop` at the WebSocket"),
    Metric(
        "noise_held",
        "Noise paused the voice (audible stutter, no cut)",
        "count",
        "measured: the gate paused the page (`held`), Cadence arms only (on, local)",
    ),
    Metric("midpause_cut_in_600", "Cut in at a 0.6 s mid-sentence pause", "count", "measured"),
    Metric("midpause_cut_in_1000", "Cut in at a 1.0 s mid-sentence pause", "count", "measured"),
    Metric(
        "barge_in_duck_ms",
        "Barge-in: first word to the voice ducking",
        "ms",
        "measured at the WebSocket (no sound card)",
    ),
    Metric(
        "yield_resumed",
        'Goes on after a short "evet" / "hı hı"',
        "count",
        "measured: no `stop`, the voice plays on",
        lower_is_better=False,
    ),
    Metric("side_talk_answered", "Side talk answered", "count", "measured: agent audio in 6 s"),
    Metric("agent_lines_unanswered", "Lines for the agent left unanswered", "count", "measured"),
    Metric(
        "dead_air_ms",
        "Longest silence during an 8 s tool",
        "ms",
        "measured: tool call to the first sound after its result (page murmur not simulated)",
        scene_kind="work",
    ),
    Metric(
        "dead_air_heard_ms",
        "Longest silence during a tool, page murmur included (simulated)",
        "ms",
        "simulated: the page's work murmur and playback cushion replayed from its JavaScript "
        "constants (bench/heard.py)",
        scene_kind="work",
    ),
    Metric("reply_first_audio_ms", "User stops -> reply first audio", "ms", "measured"),
    Metric(
        "reply_heard_ms",
        "User stops -> reply first audio heard, cushion included (simulated)",
        "ms",
        "simulated: the page's playback cushion (worklets.js) replayed on the measured audio",
    ),
    Metric(
        "listening_sound_ms",
        "User stops -> first sound (listening sound when due)",
        "ms",
        "simulated: the page's listening-sound rule replayed, chance roll skipped",
    ),
)
METRIC_NAMES = tuple(metric.name for metric in METRICS)


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..1); the median of two is the lower one."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def timing(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(values),
        "p50": round(percentile(values, 0.5)),
        "p95": round(percentile(values, 0.95)),
    }


def count(flags: list[bool]) -> dict[str, Any]:
    return {"n": len(flags), "count": sum(flags)}


def score(results: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    """``{language: {arm: {metric: summary}}}`` from ``SceneResult.as_dict()`` rows. Rows with an
    error and outcomes that did not happen (no reply to talk over) are left out of n."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in results:
        groups.setdefault((row["language"], row["arm"]), []).append(row)
    for (language, arm), rows in sorted(groups.items()):
        ok = [row for row in rows if not row.get("error")]
        # A task request is answered by the tool, not by talk: its first sound is dead air's.
        turns = [turn for row in ok if row["kind"] != "work" for turn in row.get("turns", [])]
        lines = [line for row in ok for line in row.get("lines", [])]

        def flags(kind: str, key: str, rows: list[dict[str, Any]] = ok) -> list[bool]:
            return [bool(r[key]) for r in rows if r["kind"] == kind and r[key] is not None]

        midpause = {
            pause: [
                bool(r["cut_in"])
                for r in ok
                if r["kind"] == "midpause" and r["pause_ms"] == pause and r["cut_in"] is not None
            ]
            for pause in (600, 1000)
        }
        summary = {
            "false_cut_in": count(flags("noise", "cut_in")),
            # Only Cadence's gate pauses the page (on and local); runs before this field lack it.
            "noise_held": count(
                [
                    bool(r["held"])
                    for r in ok
                    if arm in ("on", "local") and r["kind"] == "noise" and r.get("held") is not None
                ]
            ),
            "midpause_cut_in_600": count(midpause[600]),
            "midpause_cut_in_1000": count(midpause[1000]),
            "barge_in_duck_ms": timing(
                [r["duck_ms"] for r in ok if r["kind"] == "barge_in" and r["duck_ms"] is not None]
            ),
            "yield_resumed": count(flags("yield", "resumed")),
            "side_talk_answered": count(
                [ln["answered"] for ln in lines if ln["expect"] == "quiet"]
            ),
            "agent_lines_unanswered": count(
                [not ln["answered"] for ln in lines if ln["expect"] == "speak"]
            ),
            "dead_air_ms": timing(
                [
                    r["dead_air_ms"]
                    for r in ok
                    if r["kind"] == "work" and r["dead_air_ms"] is not None
                ]
            ),
            "dead_air_heard_ms": timing(
                [
                    r["dead_air_heard_ms"]
                    for r in ok
                    if r["kind"] == "work" and r.get("dead_air_heard_ms") is not None
                ]
            ),
            "reply_first_audio_ms": timing(
                [t["reply_ms"] for t in turns if t["reply_ms"] is not None]
            ),
            "reply_heard_ms": timing(
                [t["heard_ms"] for t in turns if t.get("heard_ms") is not None]
            ),
            "listening_sound_ms": timing(
                [t["sound_ms"] for t in turns if t["sound_ms"] is not None]
            ),
        }
        barge = [r for r in ok if r["kind"] == "barge_in"]
        summary["barge_in_duck_ms"]["missed"] = sum(r["duck_ms"] is None for r in barge)
        work = [r for r in ok if r["kind"] == "work"]
        summary["dead_air_ms"]["tool_not_called"] = sum(r["tool_called"] is False for r in work)
        summary["_errors"] = {"n": len(rows) - len(ok)}
        out.setdefault(language, {})[arm] = summary
    return out


def cell(metric: Metric, value: dict[str, Any] | None) -> str:
    if not value or not value.get("n"):
        return "n/a"
    if metric.unit == "count":
        return f"{value['count']}/{value['n']}"
    text = f"{value['p50']} / {value['p95']} ms (n={value['n']})"
    if value.get("missed"):
        text += f", {value['missed']} missed"
    if value.get("tool_not_called"):
        text += f", tool not called {value['tool_not_called']}x"
    return text


def arm_cell(metric: Metric, arm: str, value: dict[str, Any] | None) -> str:
    """A table cell: "not measured" when this arm is never asked the metric's scenes, else
    ``cell``."""
    if not measures(arm, metric.scene_kind):
        return "not measured"
    return cell(metric, value)


def unmeasured_note(arm: str) -> str:
    """One plain sentence on the scene kinds an arm is not asked, for under its table."""
    reasons = UNMEASURED[arm]
    kinds = ", ".join(f"`{kind}`" for kind in reasons)
    why = "; ".join(sorted(set(reasons.values())))
    return (
        f"{ARM_TITLES[arm]} is not measured on the {kinds} scenes ({why}): its tool rows read "
        '"not measured", they are not zero.'
    )


def scorecard_markdown(report: dict[str, Any]) -> str:
    """The Markdown scorecard of a run report (``cli.build_report``)."""
    run = report["run"]
    lines = [
        f"# cadence-bench v{report['bench_version']} scorecard",
        "",
        f"- Date: {run['date']}",
        f"- Model: `{run['model']}`",
        f"- Machine: {run['machine']}",
        f"- Mode: {'quick' if run['quick'] else 'full'}, {run['reps']} repetition(s) per scene",
        f"- Sessions: {run['sessions']}, minutes of sessions: {run['minutes']}",
        f"- Scenes: {', '.join(run['scenes'])}",
        "",
        "Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).",
    ]
    for language, arms in report["scores"].items():
        shown = [arm for arm in ARM_TITLES if arm in arms]
        header = " | ".join(["Metric", *(ARM_TITLES[arm] for arm in shown), "How"])
        lines += ["", f"## {language}", "", f"| {header} |", "|" + "---|" * (len(shown) + 2)]
        for metric in METRICS:
            title = metric.title + ("" if metric.lower_is_better else " (higher)")
            cells = [arm_cell(metric, arm, arms[arm].get(metric.name)) for arm in shown]
            lines.append("| " + " | ".join([title, *cells, metric.how]) + " |")
        errors = {arm: arms[arm].get("_errors", {}).get("n", 0) for arm in shown}
        if any(errors.values()):
            failed = ", ".join(f"{arm} {errors[arm]}" for arm in shown)
            lines += ["", f"Scene runs that failed (left out): {failed}."]
        skipped = report["run"].get("not_measured", {})
        notes = [unmeasured_note(arm) for arm in shown if arm in skipped]
        if notes:
            lines += ["", *notes]
    used = {arm for arms in report["scores"].values() for arm in arms}
    lines.append("")
    if "off" in used:
        lines += [
            "Cadence off is the same model through a bare bridge: Google's turn detection, no "
            "speech gate, no listening sounds, no system instruction.",
            "",
        ]
    if "local" in used:
        lines += [
            "Cadence local is the free on-device engine (`VoiceAgent.local`: Apple dictation, "
            "Gemma 3 4B on MLX, Pocket TTS): no key, nothing leaves this Mac.",
            "",
        ]
    lines += [
        "A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.",
        "",
    ]
    return "\n".join(lines)
