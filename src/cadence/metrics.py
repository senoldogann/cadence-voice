"""Latency measurement: where does the first-audio budget go?

LiveKit attaches a metrics report to every chat message. For the agent's reply it carries the
end-to-end latency (end of user speech -> first audio) and its parts. ``TurnLatency`` keeps the
parts that matter, ``LatencyTracker`` aggregates them and appends one JSONL row per reply, and
``cadence-latency`` summarizes such a file (exit code 1 when p95 breaks the budget, so it can
gate a CI job or a deploy).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile; ``nan`` for an empty sequence."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


@dataclass(frozen=True, slots=True)
class TurnLatency:
    """Milliseconds, per reply; optional parts are ``None`` when the provider omits them."""

    e2e_ms: float
    end_of_turn_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfb_ms: float | None = None
    after_filler: bool = False  # a filler played first, so the reply started after its playout

    @property
    def pipeline_ms(self) -> float | None:
        """How long the reply took to be *ready*: LLM first token + TTS first byte (+ end of turn).

        Unlike ``e2e_ms`` this does not include the time a filler spent playing in front of the
        reply, so it is the right signal for deciding whether a filler is needed at all. The
        end-of-turn delay is added when known; LiveKit reports it on the *user's* message, so the
        adapter hands it over (see ``agent.py``).
        """
        if self.llm_ttft_ms is None or self.tts_ttfb_ms is None:
            return None
        return self.llm_ttft_ms + self.tts_ttfb_ms + (self.end_of_turn_ms or 0.0)

    def for_filler_decision_ms(self) -> float | None:
        """The latency to feed back to the filler policy, or ``None`` when it cannot be trusted.

        Without a filler the end-to-end number is exact. After a filler it is inflated by the
        filler's own playout, so only the pipeline parts may be used.
        """
        if self.pipeline_ms is not None:
            return self.pipeline_ms
        return None if self.after_filler else self.e2e_ms

    @classmethod
    def from_report(
        cls, report: Mapping[str, Any] | None, *, after_filler: bool = False
    ) -> TurnLatency | None:
        """Build from a LiveKit ``ChatMessage.metrics`` mapping (values are seconds)."""
        if not report or "e2e_latency" not in report:
            return None

        def ms(key: str) -> float | None:
            value = report.get(key)
            return None if value is None else float(value) * 1000

        return cls(
            e2e_ms=float(report["e2e_latency"]) * 1000,
            end_of_turn_ms=ms("end_of_turn_delay"),
            llm_ttft_ms=ms("llm_node_ttft"),
            tts_ttfb_ms=ms("tts_node_ttfb"),
            after_filler=after_filler,
        )


class LatencyTracker:
    def __init__(self, budget_ms: float = 700, path: str | Path | None = None) -> None:
        self.budget_ms = budget_ms
        self._path = Path(path) if path else None
        self.samples: list[TurnLatency] = []

    def record(self, sample: TurnLatency, *, at: float) -> None:
        self.samples.append(sample)
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        row = {"t": at, **asdict(sample), "over_budget": sample.e2e_ms > self.budget_ms}
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def summary(self) -> dict[str, Any]:
        return summarize(self.samples, self.budget_ms)


def summarize(samples: Sequence[TurnLatency], budget_ms: float) -> dict[str, Any]:
    n = len(samples)
    if n == 0:
        return {"n": 0, "budget_ms": budget_ms}
    e2e = [s.e2e_ms for s in samples]

    def median_of(attr: str) -> int | None:
        values = [getattr(s, attr) for s in samples if getattr(s, attr) is not None]
        return round(percentile(values, 50)) if values else None

    return {
        "n": n,
        "budget_ms": budget_ms,
        "p50_ms": round(percentile(e2e, 50)),
        "p95_ms": round(percentile(e2e, 95)),
        "over_budget_pct": round(100 * sum(x > budget_ms for x in e2e) / n, 1),
        "after_filler": sum(s.after_filler for s in samples),
        "median_parts_ms": {
            "end_of_turn": median_of("end_of_turn_ms"),
            "llm_ttft": median_of("llm_ttft_ms"),
            "tts_ttfb": median_of("tts_ttfb_ms"),
        },
    }


def _load(path: Path) -> list[TurnLatency]:
    samples: list[TurnLatency] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        samples.append(
            TurnLatency(
                e2e_ms=row["e2e_ms"],
                end_of_turn_ms=row.get("end_of_turn_ms"),
                llm_ttft_ms=row.get("llm_ttft_ms"),
                tts_ttfb_ms=row.get("tts_ttfb_ms"),
                after_filler=bool(row.get("after_filler", False)),
            )
        )
    return samples


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize a Cadence latency log.")
    parser.add_argument("path", nargs="?", default="metrics/latency.jsonl", type=Path)
    parser.add_argument("--budget-ms", type=float, default=700)
    args = parser.parse_args(argv)
    if not args.path.exists():
        print(f"no such file: {args.path}", file=sys.stderr)
        return 2
    summary = summarize(_load(args.path), args.budget_ms)
    print(json.dumps(summary, indent=2))
    p95 = summary.get("p95_ms")
    return 1 if p95 is not None and p95 > args.budget_ms else 0


if __name__ == "__main__":
    raise SystemExit(main())
