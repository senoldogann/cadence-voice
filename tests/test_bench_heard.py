"""The bench's simulation of what the page plays: the cushion and the work murmur, from its JS."""

from __future__ import annotations

from pathlib import Path

import pytest

from cadence.bench import heard
from cadence.bench.heard import HeardPlayer, PageConstants, read_page_constants
from cadence.bench.page import FakePage, load_think_clips
from cadence.bench.scoring import METRICS, score
from cadence.local.server import STATIC

FRAME = 960  # 20 ms at 24 kHz, bytes


def constants(**change: object) -> PageConstants:
    base = {
        "work_quiet_ms": 2500,
        "work_murmur_gap_ms": 8000,
        "work_murmurs": 2,
        "progress_hold_ms": 0,
        "cushion": 2400,
        "cushion_grow": 1200,
        "cushion_max": 7200,
        "dry_window_s": 0.4,
    }
    base.update(change)
    return PageConstants(**base)  # type: ignore[arg-type]


def test_the_constants_are_the_pages_own() -> None:
    """Read from cadence-voice.js and worklets.js: a change there changes the simulation."""
    read = read_page_constants()
    page = (STATIC / "cadence-voice.js").read_text(encoding="utf-8")
    worklet = (STATIC / "worklets.js").read_text(encoding="utf-8")
    assert f"WORK_QUIET_MS = {read.work_quiet_ms}," in page
    assert f"WORK_MURMUR_GAP_MS = {read.work_murmur_gap_ms}," in page
    assert f"WORK_MURMURS = {read.work_murmurs};" in page
    assert f"PROGRESS_HOLD_MS = {read.progress_hold_ms};" in page
    assert f"this.cushion = {read.cushion};" in worklet
    assert f"Math.min({read.cushion_max}, this.cushion + {read.cushion_grow})" in worklet
    assert f"this.dryAt < {read.dry_window_s:g}" in worklet


def test_a_constant_that_moved_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "cadence-voice.js").write_text("const WORK_QUIET_MS = 1;", encoding="utf-8")
    (tmp_path / "worklets.js").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"cadence-voice\.js"):
        read_page_constants(tmp_path)


def play(player: HeardPlayer, start: float, seconds: float, **kw: bool) -> float:
    now = start
    while now < start + seconds - 1e-9:
        player.tick(now, held=kw.get("held", False), gate_open=kw.get("gate_open", False))
        now = round(now + 0.02, 6)
    return now


def test_a_short_start_waits_for_the_cushion() -> None:
    player = HeardPlayer(constants())
    player.audio(bytes(FRAME), 0.0)  # 20 ms, less than the 100 ms cushion
    play(player, 0.0, 0.2)
    assert player.first_sound(0.0) == pytest.approx(0.1)  # waited as long as the cushion
    whole = HeardPlayer(constants())
    whole.audio(bytes(FRAME * 10), 0.0)  # 200 ms in at once: plays at the next frame
    play(whole, 0.0, 0.1)
    assert whole.first_sound(0.0) == 0.0


def test_a_dry_spell_mid_answer_grows_the_cushion_up_to_its_cap() -> None:
    player = HeardPlayer(constants(cushion_max=4800))
    player.audio(bytes(FRAME * 10), 0.0)
    now = play(player, 0.0, 0.3)  # played out: dry
    for _ in range(3):
        player.audio(bytes(FRAME * 10), now)  # back within 0.4 s of running dry
        now = play(player, now, 0.3)
    assert player.underruns == 3
    assert player.cushion == 4800


def test_the_murmur_fills_a_long_quiet_task_twice_at_most() -> None:
    player = HeardPlayer(constants(), murmurs=[b"a" * FRAME * 5, b"b" * FRAME * 5])
    player.audio(bytes(FRAME * 5), 0.0)  # "bakıyorum": the call, then quiet
    player.set_working(True)
    play(player, 0.0, 20.0)
    # quiet 2.5 s after the last frame played (0.08 s), then 8 s after the first murmur
    assert player.murmur_times == pytest.approx([2.58, 10.58], abs=0.021)
    assert player.longest_silence_ms(0.0, 20.0) == pytest.approx(9340, abs=40)  # after them
    sources = [source for _, source in player.ticks if source]
    assert sources.count("murmur") == 10  # two clips of 100 ms


def test_no_murmur_under_the_users_voice_nor_without_a_task() -> None:
    player = HeardPlayer(constants(), murmurs=[bytes(FRAME)])
    play(player, 0.0, 5.0)  # no task
    player.set_working(True)
    play(player, 5.0, 5.0, gate_open=True)  # the user talks
    assert player.murmur_times == []
    player.set_working(False)
    assert not player.working


def test_agent_audio_restarts_the_quiet() -> None:
    player = HeardPlayer(constants(work_quiet_ms=1000), murmurs=[bytes(FRAME)])
    player.audio(bytes(FRAME * 5), 0.0)
    player.set_working(True)
    now = play(player, 0.0, 0.8)
    player.audio(bytes(FRAME * 10), now)
    play(player, now, 1.5)
    assert player.murmur_times == pytest.approx([now + 0.18 + 1.0], abs=0.021)


def test_no_murmur_just_after_a_progress_line_went_to_the_model() -> None:
    player = HeardPlayer(
        constants(work_quiet_ms=1300, progress_hold_ms=1500), murmurs=[bytes(FRAME)]
    )
    player.set_working(True)
    player.progress(0.6)  # the server's line after 0.6 s of quiet
    play(player, 0.0, 3.0)
    assert player.murmur_times == pytest.approx([2.1], abs=0.021)  # not at 1.3 s


def test_the_gate_drops_a_clip_alone_and_stop_drops_everything() -> None:
    player = HeardPlayer(constants())
    player.audio(bytes(FRAME), 0.0, source="ack")
    player.gate_opened()
    assert not player.queue
    player.audio(bytes(FRAME), 0.0, source="ack")
    player.audio(bytes(FRAME), 0.0)
    player.gate_opened()  # an answer queued behind it: the server decides
    assert player.queued_samples == FRAME
    player.stop()
    assert not player.busy
    held = HeardPlayer(constants())
    held.audio(bytes(FRAME * 10), 0.0)
    play(held, 0.0, 0.2, held=True)
    assert held.first_sound(0.0) is None


def test_the_fake_page_feeds_the_simulation() -> None:
    page = FakePage(ws=None, ack_clips=lambda _: [bytes(FRAME)], murmur_clips=load_think_clips)
    page.on_message({"type": "acks", "folder": "Kore"}, 0.0)
    assert page.heard.murmurs  # the voice's think sounds
    page.on_message({"type": "working", "on": True}, 0.0)
    assert page.heard.working
    page.on_message({"type": "progress"}, 0.5)
    assert page.heard.last_progress_at == 0.5
    page.heard.audio(bytes(FRAME), 0.0)
    page.on_message({"type": "stop"}, 0.1)
    assert not page.heard.queue
    page.heard.audio(bytes(FRAME), 0.2, source="ack")
    page.on_message({"type": "gate", "open": True}, 0.3)
    assert not page.heard.queue
    page.tick(bytes(640), 0.4)
    assert page.heard.ticks[-1] == (0.4, "")


def test_simulated_rows_are_scored_and_labelled() -> None:
    rows = [
        {
            "language": "tr",
            "arm": "on",
            "kind": "work",
            "dead_air_ms": 1300.0,
            "dead_air_heard_ms": 1400.0,
            "tool_called": True,
            "turns": [],
            "lines": [],
        },
        {
            "language": "tr",
            "arm": "on",
            "kind": "side_talk",
            "turns": [{"reply_ms": 1000.0, "sound_ms": 250.0, "ack": True, "heard_ms": 1100.0}],
            "lines": [],
        },
    ]
    on = score(rows)["tr"]["on"]
    assert on["dead_air_heard_ms"]["p50"] == 1400
    assert on["reply_heard_ms"]["p50"] == 1100
    titles = {metric.name: metric for metric in METRICS}
    for name in ("dead_air_heard_ms", "reply_heard_ms"):
        assert titles[name].title.endswith("(simulated)")
        assert titles[name].how.startswith("simulated")


def test_the_module_reads_the_shipped_page_by_default() -> None:
    assert heard._static() == STATIC
