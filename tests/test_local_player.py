"""The page's speaker worklet, run in Node: how Dot pauses, picks up again and stops."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WORKLETS = Path(__file__).parents[1] / "src" / "cadence" / "local" / "static" / "worklets.js"

# A stand-in for Dot's voice at 24 kHz: 200 ms "words" (a 220 Hz tone with 10 ms edges) and
# 80 ms gaps. The page plays it at 48 kHz in 128-sample quanta, as Chrome and Safari do.
HARNESS = r"""
const fs = require('fs'), vm = require('vm');
const classes = {};
globalThis.sampleRate = 48000; globalThis.currentTime = 0;
globalThis.AudioWorkletProcessor = class { constructor() { this.port = { postMessage() {} }; } };
globalThis.registerProcessor = (name, cls) => { classes[name] = cls; };
const [file, plan] = process.argv.slice(-2);
vm.runInThisContext(fs.readFileSync(file, 'utf8'));
const player = new classes['speaker-player']();
const send = (data) => player.port.onmessage({ data });
const voice = [];
for (let w = 0; w < 11; w++) {
  for (let i = 0; i < 4800; i++) {
    const edge = Math.min(1, i / 240, (4800 - i) / 240);
    voice.push(0.3 * edge * Math.sin(2 * Math.PI * 220 * i / 24000));
  }
  for (let i = 0; i < 1920; i++) voice.push(0);
}
for (let at = 0; at < voice.length; at += 960) { // 40 ms chunks, as Gemini sends them
  const ints = Int16Array.from(voice.slice(at, at + 960), (v) => Math.round(v * 32767));
  send({ pcm: ints.buffer });
}
const out = [];
const run = (ms) => {
  for (let q = 0; q < ms * 48 / 128; q++) {
    const quantum = new Float32Array(128);
    player.process([], [[quantum]]);
    globalThis.currentTime += 128 / 48000;
    out.push(...quantum);
  }
};
const result = {};
run(1000);                                   // mid-word: words run 0-200, 280-480, ... 840-1040
send({ pause: true });
run(70); result.fadeMs = out.length / 48;
const pausedFrom = out.length;
run(300);
result.pausedPeak = Math.max(...out.slice(pausedFrom).map(Math.abs));
if (plan === 'resume') {
  result.unheardPaused = player.unheardMs();
  send({ resume: true });
  result.unheardResumed = player.unheardMs();
  const again = player.queue[0];
  let sum = 0; for (let i = 0; i < 240; i++) sum += again[i] * again[i];
  result.firstWindowRms = Math.sqrt(sum / 240);
  result.againMs = again.length / 24;
} else {
  send({ stop: true });
}
run(3000);
let step = 0;
for (let i = 1; i < out.length; i++) step = Math.max(step, Math.abs(out[i] - out[i - 1]));
result.maxStep = step;
result.tailPeak = Math.max(...out.slice(out.length - 48000).map(Math.abs));
result.playedMs = out.filter((v) => Math.abs(v) > 1e-4).length / 48;
console.log(JSON.stringify(result));
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def play(plan: str) -> dict[str, float]:
    done = subprocess.run(
        ["node", "-e", HARNESS, str(WORKLETS), plan],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(done.stdout)


@needs_node
def test_a_pause_goes_quiet_in_60_ms_and_loses_nothing() -> None:
    result = play("resume")
    assert result["pausedPeak"] < 1e-6  # silent while the user speaks
    # the whole answer still plays, plus the stretch said again
    assert result["playedMs"] > 11 * 200 * 0.95


@needs_node
def test_resuming_picks_up_at_the_gap_before_the_word_that_was_talked_over() -> None:
    result = play("resume")
    assert result["firstWindowRms"] < 0.01  # starts in the gap, not mid-syllable
    # the word cut at ~1000 ms began at 840 ms: it is said again from its start (gap 760-840)
    assert 150 < result["againMs"] < 400


@needs_node
def test_no_click_at_the_pause_the_resume_or_the_stop() -> None:
    # a 220 Hz tone at 0.3 moves at most ~0.009 per sample; a hard cut is a step of ~0.3
    assert play("resume")["maxStep"] < 0.02
    assert play("stop")["maxStep"] < 0.02


@needs_node
def test_a_stop_drops_the_rest_of_the_answer() -> None:
    result = play("stop")
    assert result["tailPeak"] == 0
    assert result["playedMs"] < 1100


@needs_node
def test_the_stretch_said_again_does_not_count_as_unheard() -> None:
    result = play("resume")
    assert result["unheardResumed"] == pytest.approx(result["unheardPaused"], abs=1)
