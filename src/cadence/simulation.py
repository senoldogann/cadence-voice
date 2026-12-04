"""Replay conversations through the core, with no audio, no network and no API keys.

Two kinds of input:

* **scenarios** (``scenarios/*.json``): hand-written event timelines with expectations. They
  pin down behavior ("no backchannel after a question", "a filler only when replies are slow")
  and run in CI in milliseconds;
* **recordings** (``--replay session.jsonl``): real sessions captured by ``SessionRecorder``,
  to see what the current policy would do with yesterday's conversation.

Scenario file::

    {
      "name": "...", "description": "...", "locale": "tr", "seed": 7,
      "settings": {"backchannel_cooldown_s": 5.0},          # optional overrides
      "backchannel_audio_ready": true,                      # false: the clips are not rendered yet
      "events": [{"type": "user_speech_started", "t": 0.0}, ...],
      "expect": {
        "counts":    {"backchannel": [1, 3], "filler": 0},   # int or [min, max]
        "functions": ["continue", "empathy"],                # backchannel functions, in order
        "notes":     ["resume"],                             # context-note topics, in order
        "paces":     ["fast"],                               # announced pace classes, in order
        "reasons":   {"question": 1}                         # trace reasons, int or [min, max]
      }
    }
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .actions import Action, Backchannel, ContextNote, PaceChanged
from .coordinator import TraceEntry, TurnCoordinator
from .events import Event, UserSpeechEnded, UserSpeechStarted, event_from_dict
from .locales import get_locale
from .markers import MarkerPicker
from .recorder import load_events
from .settings import Settings

Range = int | list[int]


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    description: str
    locale: str
    seed: int
    settings: dict[str, Any]
    events: list[Event]
    expect: dict[str, Any]
    backchannel_audio_ready: bool = True


@dataclass(slots=True)
class Outcome:
    actions: list[Action]
    trace: list[TraceEntry]
    user_speaking_s: float

    def count(self, kind: str) -> int:
        return sum(1 for a in self.actions if a.kind == kind)


@dataclass(slots=True)
class Result:
    scenario: str
    outcome: Outcome
    failures: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


def run(
    events: Sequence[Event],
    *,
    locale: str,
    seed: int,
    settings: Settings | None = None,
    backchannel_audio_ready: bool = True,
) -> Outcome:
    """Feed ``events`` to a fresh coordinator and collect what it decided."""
    cfg = settings or Settings()
    loc = get_locale(locale)
    coordinator = TurnCoordinator(
        cfg,
        loc,
        MarkerPicker(loc.markers, seed=seed),
        backchannel_audio_ready=backchannel_audio_ready,
    )
    actions: list[Action] = []
    for event in events:
        actions.extend(coordinator.handle(event))
    return Outcome(actions, list(coordinator.trace), _user_speaking_seconds(events))


def _user_speaking_seconds(events: Sequence[Event]) -> float:
    total, started = 0.0, None
    for event in events:
        if isinstance(event, UserSpeechStarted) and started is None:
            started = event.t
        elif isinstance(event, UserSpeechEnded) and started is not None:
            total += event.t - started
            started = None
    return total


def load_scenario(path: Path) -> Scenario:
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        return Scenario(
            name=raw["name"],
            description=raw.get("description", ""),
            locale=raw.get("locale", "tr"),
            seed=int(raw.get("seed", 0)),
            settings=dict(raw.get("settings", {})),
            events=[event_from_dict(e) for e in raw["events"]],
            expect=dict(raw.get("expect", {})),
            backchannel_audio_ready=bool(raw.get("backchannel_audio_ready", True)),
        )
    except KeyError as exc:
        raise ValueError(f"{path}: missing key {exc}") from exc


def _within(value: int, spec: Range) -> bool:
    low, high = (spec, spec) if isinstance(spec, int) else (spec[0], spec[1])
    return low <= value <= high


def check(scenario: Scenario, outcome: Outcome) -> list[str]:
    failures: list[str] = []
    expect = scenario.expect

    for kind, spec in expect.get("counts", {}).items():
        got = outcome.count(kind)
        if not _within(got, spec):
            failures.append(f"count[{kind}] = {got}, expected {spec}")

    if "functions" in expect:
        got_functions = [a.function.value for a in outcome.actions if isinstance(a, Backchannel)]
        if got_functions != expect["functions"]:
            failures.append(
                f"backchannel functions {got_functions}, expected {expect['functions']}"
            )

    if "notes" in expect:
        got_notes = [a.topic for a in outcome.actions if isinstance(a, ContextNote)]
        if got_notes != expect["notes"]:
            failures.append(f"context notes {got_notes}, expected {expect['notes']}")

    if "paces" in expect:
        got_paces = [a.pace.value for a in outcome.actions if isinstance(a, PaceChanged)]
        if got_paces != expect["paces"]:
            failures.append(f"announced paces {got_paces}, expected {expect['paces']}")

    reasons = Counter(entry.reason for entry in outcome.trace)
    for reason, spec in expect.get("reasons", {}).items():
        if not _within(reasons[reason], spec):
            failures.append(f"reason[{reason}] seen {reasons[reason]}x, expected {spec}")

    return failures


def evaluate(scenario: Scenario) -> Result:
    cfg = Settings().with_overrides(**scenario.settings)
    outcome = run(
        scenario.events,
        locale=scenario.locale,
        seed=scenario.seed,
        settings=cfg,
        backchannel_audio_ready=scenario.backchannel_audio_ready,
    )
    return Result(scenario.name, outcome, check(scenario, outcome))


def load_scenarios(directory: Path) -> list[Scenario]:
    return [load_scenario(p) for p in sorted(directory.glob("*.json"))]


# ------------------------------------------------------------------------------ report


def _summary_line(result: Result) -> str:
    o = result.outcome
    mark = "PASS" if result.passed else "FAIL"
    return (
        f"{mark}  {result.scenario:<44} "
        f"backchannel={o.count('backchannel')} opener={o.count('opener')} "
        f"filler={o.count('filler')} takeover={o.count('takeover')} "
        f"notes={o.count('context_note')} pace={o.count('pace_changed')}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cadence-eval", description="Replay conversation scenarios through the Cadence core."
    )
    parser.add_argument("directory", nargs="?", type=Path, default=Path("scenarios"))
    parser.add_argument("--replay", type=Path, help="a session recorded as JSONL")
    parser.add_argument("--locale", default="tr", help="locale for --replay (default: tr)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    if args.replay:
        outcome = run(load_events(args.replay), locale=args.locale, seed=0)
        for action in outcome.actions:
            print(f"{action.t:8.2f}s  {action.kind:<13} {getattr(action, 'text', '')}")
        print(
            f"\n{len(outcome.actions)} actions over {outcome.user_speaking_s:.1f}s of user speech"
        )
        return 0

    scenarios = load_scenarios(args.directory)
    if not scenarios:
        print(f"no scenarios found in {args.directory}", file=sys.stderr)
        return 2
    results = [evaluate(s) for s in scenarios]

    if args.json:
        print(
            json.dumps(
                [
                    {"scenario": r.scenario, "passed": r.passed, "failures": r.failures}
                    for r in results
                ],
                indent=2,
            )
        )
    else:
        for r in results:
            print(_summary_line(r))
            for failure in r.failures:
                print(f"        - {failure}")
        speaking = sum(r.outcome.user_speaking_s for r in results)
        backchannels = sum(r.outcome.count("backchannel") for r in results)
        if speaking:
            print(
                f"\nbackchannel rate: {60 * backchannels / speaking:.1f} per minute of user speech"
            )
        passed = sum(r.passed for r in results)
        print(f"{passed}/{len(results)} scenarios passed")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
