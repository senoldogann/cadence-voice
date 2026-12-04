import json
import math

import pytest

from cadence.metrics import LatencyTracker, TurnLatency, main, percentile, summarize


def test_percentile_interpolates_and_handles_edges():
    assert percentile([100, 200, 300, 400], 50) == 250
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 100) == 5
    assert math.isnan(percentile([], 50))


def test_turn_latency_from_a_livekit_report_converts_seconds_to_milliseconds():
    report = {
        "e2e_latency": 0.62,
        "end_of_turn_delay": 0.3,
        "llm_node_ttft": 0.21,
        "tts_node_ttfb": 0.09,
        "transcription_delay": 0.05,
    }
    latency = TurnLatency.from_report(report)
    assert latency == TurnLatency(
        e2e_ms=pytest.approx(620),
        end_of_turn_ms=pytest.approx(300),
        llm_ttft_ms=pytest.approx(210),
        tts_ttfb_ms=pytest.approx(90),
    )


@pytest.mark.parametrize("report", [None, {}, {"llm_node_ttft": 0.2}])
def test_reports_without_end_to_end_latency_are_ignored(report):
    assert TurnLatency.from_report(report) is None


def test_partial_reports_keep_missing_parts_as_none():
    latency = TurnLatency.from_report({"e2e_latency": 0.5})
    assert latency is not None
    assert latency.llm_ttft_ms is None


def test_tracker_records_rows_and_summarises(tmp_path):
    path = tmp_path / "m" / "latency.jsonl"
    tracker = LatencyTracker(budget_ms=700, path=path)
    tracker.record(TurnLatency(500, 300, 150, 60), at=10.0)
    tracker.record(TurnLatency(1200, 400, 600, 90), at=20.0)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["over_budget"] for r in rows] == [False, True]
    summary = tracker.summary()
    assert summary["n"] == 2
    assert summary["over_budget_pct"] == 50.0
    assert summary["median_parts_ms"] == {"end_of_turn": 350, "llm_ttft": 375, "tts_ttfb": 75}


def test_summary_of_nothing_is_just_the_budget():
    assert summarize([], 700) == {"n": 0, "budget_ms": 700}


def test_cli_exit_code_gates_on_p95(tmp_path, capsys):
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    for path, e2e in ((good, 400), (bad, 1500)):
        tracker = LatencyTracker(path=path)
        for i in range(5):
            tracker.record(TurnLatency(e2e), at=float(i))
    assert main([str(good)]) == 0
    assert main([str(bad)]) == 1
    assert '"p95_ms": 1500' in capsys.readouterr().out
    assert main([str(tmp_path / "missing.jsonl")]) == 2


def test_pipeline_latency_excludes_the_playout_of_a_filler():
    after_filler = TurnLatency(
        e2e_ms=2100, end_of_turn_ms=300, llm_ttft_ms=250, tts_ttfb_ms=90, after_filler=True
    )
    assert after_filler.pipeline_ms == 640
    assert after_filler.for_filler_decision_ms() == 640


def test_without_pipeline_parts_a_filler_turn_cannot_be_trusted_but_a_plain_turn_can():
    assert TurnLatency(e2e_ms=2100, after_filler=True).for_filler_decision_ms() is None
    assert TurnLatency(e2e_ms=900).for_filler_decision_ms() == 900


def test_filler_turns_are_marked_in_the_log_and_counted_in_the_summary(tmp_path):
    path = tmp_path / "latency.jsonl"
    tracker = LatencyTracker(path=path)
    tracker.record(TurnLatency(500), at=1.0)
    tracker.record(TurnLatency(1800, after_filler=True), at=2.0)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["after_filler"] for r in rows] == [False, True]
    assert tracker.summary()["after_filler"] == 1
    assert main([str(path)]) in (0, 1)  # the log round-trips through the CLI
