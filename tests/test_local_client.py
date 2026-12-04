"""The browser client's life cycle, in Node with a fake browser: start, stop, retry, voices.

Web Audio, the WebSocket and the microphone are stubs that record what the client did with them;
each scenario prints its observations as JSON for the assertions here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

CLIENT = Path(__file__).parents[1] / "src" / "cadence" / "local" / "static" / "cadence-voice.js"

BROWSER = r"""
const fs = require('fs');
const seen = { contexts: [], sockets: [], tracksStopped: 0, closes: 0, micRequests: 0 };
let micAnswers = [];  // per getUserMedia call: 'deny', 'allow', or a function that settles it later
globalThis.document = { currentScript: { src: 'http://host/voice/static/cadence-voice.js' } };
globalThis.location = { href: 'http://host/voice/' };
globalThis.fetch = async () => ({ json: async () => [], arrayBuffer: async () => new ArrayBuffer(0) });
const node = () => ({ connect: (next) => next || node(), gain: { value: 1 }, port: { postMessage() {} } });
globalThis.AudioContext = class {
  constructor() { this.closed = false; this.destination = node();
    this.audioWorklet = { addModule: async (url) => { this.module = url; } }; seen.contexts.push(this); }
  createGain() { return node(); }
  createMediaStreamSource() { return node(); }
  close() { this.closed = true; }
};
globalThis.AudioWorkletNode = class { constructor() { Object.assign(this, node()); } };
globalThis.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; seen.sockets.push(this);
    setTimeout(() => { this.readyState = 1; this.onopen && this.onopen(); }, 0); }
  send(data) { this.sent.push(data); }
  close() { if (this.readyState === 3) return; this.readyState = 3; this.onclose && this.onclose(); }
};
const stream = () => ({ getTracks: () => [{ stop: () => { seen.tracksStopped += 1; } }] });
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { mediaDevices: { getUserMedia: () => {
  seen.micRequests += 1;
  const answer = micAnswers.shift() || 'allow';
  if (answer === 'deny') return Promise.reject(new Error('NotAllowedError'));
  if (answer === 'later') return new Promise((resolve) => { seen.grant = () => resolve(stream()); });
  return Promise.resolve(stream());
} } } });
require('vm').runInThisContext(fs.readFileSync(process.argv[process.argv.length - 2], 'utf8'));
const tick = () => new Promise((resolve) => setTimeout(resolve, 5));
const settle = (promise) => promise.then(() => 'ok', (error) => 'error: ' + error.message);
const report = (extra) => console.log(JSON.stringify({
  contexts: seen.contexts.length, contextsClosed: seen.contexts.filter((c) => c.closed).length,
  sockets: seen.sockets.map((s) => s.url), socketsOpen: seen.sockets.filter((s) => s.readyState === 1).length,
  module: seen.contexts.length ? seen.contexts[0].module : null,
  tracksStopped: seen.tracksStopped, closes: seen.closes, micRequests: seen.micRequests, ...extra }));
const scenarios = {
  async denied_then_retried() {
    micAnswers = ['deny', 'allow'];
    const voice = CadenceVoice({});
    const first = await settle(voice.start());
    const second = await settle(voice.start());
    report({ first, second });
  },
  async stopped_while_asking_for_the_mic() {
    micAnswers = ['later'];
    const voice = CadenceVoice({});
    const started = settle(voice.start());
    while (!seen.grant) await tick();
    voice.stop();
    seen.grant();
    report({ start: await started });
  },
  async stop_is_not_a_drop_but_a_server_close_is() {
    const voice = CadenceVoice({ onClose: () => { seen.closes += 1; } });
    await voice.start();
    voice.stop();
    const again = CadenceVoice({ onClose: () => { seen.closes += 1; } });
    await again.start();
    seen.sockets[seen.sockets.length - 1].close();  // the server went away
    report({});
  },
  async a_voice_picked_before_start_is_used() {
    const voice = CadenceVoice({});
    await voice.setVoice('Charon');
    await voice.start();
    await voice.setVoice('Kore');
    report({ voice: voice.voice });
  },
  async voice_changed_while_starting() {
    micAnswers = ['later'];
    const voice = CadenceVoice({});
    const started = voice.start();
    while (!seen.grant) await tick();
    const switched = voice.setVoice('Charon');
    seen.grant();
    await started;
    await switched;
    report({ voice: voice.voice });
  },
  async two_starts_share_one_session() {
    const voice = CadenceVoice({});
    await Promise.all([voice.start(), voice.start()]);
    report({});
  },
};
scenarios[process.argv[process.argv.length - 1]]().catch((error) => { console.log(JSON.stringify({ crash: String(error) })); });
"""

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def play(scenario: str) -> dict[str, Any]:
    done = subprocess.run(
        ["node", "-e", BROWSER, str(CLIENT), scenario],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    result: dict[str, Any] = json.loads(done.stdout)
    return result


@needs_node
def test_a_denied_microphone_releases_everything_and_a_retry_works() -> None:
    seen = play("denied_then_retried")
    assert seen["first"] == "error: NotAllowedError"
    assert seen["second"] == "ok"
    assert seen["contexts"] == 2
    assert seen["contextsClosed"] == 1  # the failed attempt's, not the live one
    assert seen["socketsOpen"] == 1


@needs_node
def test_stop_while_the_browser_asks_for_the_mic_turns_the_mic_off() -> None:
    seen = play("stopped_while_asking_for_the_mic")
    assert seen["start"] == "error: stopped"
    assert seen["tracksStopped"] == 1
    assert seen["contextsClosed"] == 1
    assert seen["socketsOpen"] == 0


@needs_node
def test_only_a_server_close_is_reported_as_a_drop() -> None:
    assert play("stop_is_not_a_drop_but_a_server_close_is")["closes"] == 1


@needs_node
def test_the_socket_and_the_assets_resolve_next_to_the_script() -> None:
    seen = play("a_voice_picked_before_start_is_used")
    assert seen["sockets"] == ["ws://host/voice/ws?voice=Charon", "ws://host/voice/ws?voice=Kore"]
    assert seen["module"] == "http://host/voice/static/worklets.js"
    assert seen["voice"] == "Kore"
    assert seen["socketsOpen"] == 1  # the first voice's session is closed


@needs_node
def test_a_voice_picked_while_starting_is_the_one_that_talks() -> None:
    seen = play("voice_changed_while_starting")
    assert seen["sockets"][-1] == "ws://host/voice/ws?voice=Charon"
    assert seen["socketsOpen"] == 1


@needs_node
def test_two_starts_at_once_make_one_session() -> None:
    seen = play("two_starts_share_one_session")
    assert (seen["contexts"], seen["micRequests"], len(seen["sockets"])) == (1, 1, 1)
