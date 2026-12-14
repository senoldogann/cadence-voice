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
const seen = { contexts: [], sockets: [], worklets: [], tracksStopped: 0, closes: 0, micRequests: 0 };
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
globalThis.AudioWorkletNode = class {
  constructor(_ctx, name) { Object.assign(this, node()); this.name = name; seen.worklets.push(this); }
};
globalThis.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; seen.sockets.push(this);
    setTimeout(() => { this.readyState = 1; this.onopen && this.onopen(); }, 0); }
  send(data) { this.sent.push(typeof data === 'string' ? data : 'binary:' + (data.byteLength || 0)); }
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
  async explicit_pause() {
    const voice = CadenceVoice({});
    await voice.start();
    const timers = new Set();
    globalThis.setTimeout = (fn) => { timers.add(fn); return fn; };
    globalThis.clearTimeout = (fn) => timers.delete(fn);
    const player = seen.worklets.find((item) => item.name === 'speaker-player');
    const mic = seen.worklets.find((item) => item.name === 'mic-capture');
    const messages = [];
    player.port.postMessage = (data) => messages.push(data);
    player.port.onmessage({data: {queued: 100, level: 0}});
    const receive = (msg) => seen.sockets[0].onmessage({data: JSON.stringify(msg)});
    receive({type:'turns', own:true});
    receive({type:'gate', open:true});
    receive({type:'pause'});
    mic.port.onmessage({data: new Int16Array(320).fill(4000).buffer});
    for (const fn of timers) fn();
    const during = messages.slice();
    receive({type:'resume'});
    report({during, messages});
  },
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
  async without_a_ticket_hello_is_the_first_frame() {
    const voice = CadenceVoice({});
    await voice.start();
    const mic = seen.worklets.find((item) => item.name === 'mic-capture');
    mic.port.onmessage({ data: new ArrayBuffer(640) });
    report({ sent: seen.sockets[0].sent.slice(0, 2) });
  },
  async the_ticket_is_the_first_frame_and_nothing_precedes_it() {
    let resolveTicket;
    const voice = CadenceVoice({
      firstMessage: () => new Promise((resolve) => { resolveTicket = resolve; }),
    });
    const starting = voice.start();
    for (let i = 0; i < 20 && !resolveTicket; i++) await tick();
    if (!resolveTicket) {
      report({ during: ['provider was not called'], sent: seen.sockets.length ? seen.sockets[0].sent : [] });
      return;
    }
    const player = seen.worklets.find((item) => item.name === 'speaker-player');
    const reportFrame = { queued: 0, level: 0, playedMs: 0, underruns: 0, rewinds: 0, queuedMs: 0, cushionMs: 0 };
    for (let i = 0; i < 5; i++) player.port.onmessage({ data: reportFrame });
    const during = seen.sockets[0].sent.slice();
    resolveTicket('ticket-1');
    await starting;
    const mic = seen.worklets.find((item) => item.name === 'mic-capture');
    mic.port.onmessage({ data: new ArrayBuffer(640) });
    report({ during, sent: seen.sockets[0].sent });
  },
  async a_string_ticket_is_sent_as_given() {
    const voice = CadenceVoice({ firstMessage: 'ticket-1' });
    await voice.start();
    report({ first: seen.sockets[0].sent[0], second: seen.sockets[0].sent[1] });
  },
  async a_failing_ticket_provider_sends_nothing() {
    const voice = CadenceVoice({ firstMessage: async () => { throw new Error('no ticket'); } });
    const start = await settle(voice.start());
    report({
      start,
      sent: seen.sockets.length ? seen.sockets[0].sent : [],
      open: seen.sockets.filter((socket) => socket.readyState === 1).length,
      contextsClosed: seen.contexts.filter((context) => context.closed).length,
    });
  },
  async a_ticket_that_is_not_a_string_sends_nothing() {
    const voice = CadenceVoice({ firstMessage: () => 42 });
    const start = await settle(voice.start());
    report({ start, sent: seen.sockets.length ? seen.sockets[0].sent : [] });
  },
  async the_server_closing_on_the_ticket_rejects_start() {
    const send = globalThis.WebSocket.prototype.send;
    globalThis.WebSocket.prototype.send = function (data) {
      send.call(this, data);
      if (data === 'ticket-1') this.close();
    };
    const voice = CadenceVoice({ firstMessage: 'ticket-1', onClose: () => { seen.closes += 1; } });
    const start = await settle(voice.start());
    report({ start, sent: seen.sockets[0].sent, closes: seen.closes, contextsClosed: seen.contexts.filter((context) => context.closed).length });
  },
  async the_server_closing_after_the_ticket_is_a_drop() {
    const voice = CadenceVoice({ firstMessage: 'ticket-1', onClose: () => { seen.closes += 1; } });
    await voice.start();
    seen.sockets[0].close();
    await tick();
    report({ closes: seen.closes, first: seen.sockets[0].sent[0], hello: seen.sockets[0].sent[1] });
  },
  async stop_while_the_ticket_is_pending_sends_nothing() {
    let resolveTicket;
    const voice = CadenceVoice({
      firstMessage: () => new Promise((resolve) => { resolveTicket = resolve; }),
      onClose: () => { seen.closes += 1; },
    });
    const started = settle(voice.start());
    for (let i = 0; i < 20 && !resolveTicket; i++) await tick();
    if (!resolveTicket) {
      report({ start: 'provider was not called', sent: seen.sockets.length ? seen.sockets[0].sent : [], closes: seen.closes, open: 1 });
      return;
    }
    voice.stop();
    resolveTicket('late');
    report({
      start: await started,
      sent: seen.sockets[0].sent,
      closes: seen.closes,
      open: seen.sockets.filter((socket) => socket.readyState === 1).length,
    });
  },
  async each_socket_sends_its_own_ticket_first() {
    let n = 0;
    const voice = CadenceVoice({ firstMessage: () => 't' + (++n) });
    await voice.start();
    await voice.setVoice('Kore');
    report({ first: seen.sockets[0].sent.slice(0, 2), second: seen.sockets[1].sent.slice(0, 2) });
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


@needs_node
def test_without_a_ticket_hello_is_still_the_first_frame() -> None:
    seen = play("without_a_ticket_hello_is_the_first_frame")
    assert seen["sent"] == ['{"type":"hello"}', "binary:640"]


@needs_node
def test_the_ticket_goes_out_first_and_no_audio_precedes_it() -> None:
    seen = play("the_ticket_is_the_first_frame_and_nothing_precedes_it")
    assert seen["during"] == []  # player reports while the ticket is pending send nothing
    assert seen["sent"][0] == "ticket-1"
    assert seen["sent"][1] == '{"type":"hello"}'
    assert seen["sent"][2] == "binary:640"
    assert "binary:" not in "".join(seen["sent"][:2])


@needs_node
def test_a_string_ticket_is_sent_unchanged() -> None:
    seen = play("a_string_ticket_is_sent_as_given")
    assert seen["first"] == "ticket-1"
    assert seen["second"] == '{"type":"hello"}'


@needs_node
def test_a_failing_ticket_provider_sends_nothing_and_start_fails() -> None:
    seen = play("a_failing_ticket_provider_sends_nothing")
    assert seen["start"] == "error: no ticket"
    assert seen["sent"] == []
    assert seen["open"] == 0
    assert seen["contextsClosed"] == 1


@needs_node
def test_a_non_string_ticket_sends_nothing() -> None:
    seen = play("a_ticket_that_is_not_a_string_sends_nothing")
    assert seen["start"] == "error: firstMessage must return a string"
    assert seen["sent"] == []


@needs_node
def test_the_server_closing_on_the_ticket_rejects_start_cleanly() -> None:
    seen = play("the_server_closing_on_the_ticket_rejects_start")
    assert seen["start"] == "error: the voice server closed the session"
    assert seen["sent"] == ["ticket-1"]  # hello and audio never follow a refused ticket
    assert seen["closes"] == 0  # the session was never up: start() rejects, onClose does not fire
    assert seen["contextsClosed"] == 1


@needs_node
def test_the_server_closing_after_the_ticket_reports_a_drop() -> None:
    seen = play("the_server_closing_after_the_ticket_is_a_drop")
    assert seen["first"] == "ticket-1"
    assert seen["hello"] == '{"type":"hello"}'
    assert seen["closes"] == 1


@needs_node
def test_stop_while_the_ticket_is_pending_sends_nothing() -> None:
    seen = play("stop_while_the_ticket_is_pending_sends_nothing")
    assert seen["start"] == "error: stopped"
    assert seen["sent"] == []
    assert seen["closes"] == 0
    assert seen["open"] == 0


@needs_node
def test_each_new_socket_sends_its_own_ticket_first() -> None:
    seen = play("each_socket_sends_its_own_ticket_first")
    assert seen["first"] == ["t1", '{"type":"hello"}']
    assert seen["second"] == ["t2", '{"type":"hello"}']


@needs_node
def test_an_explicit_pause_prevents_the_quiet_timer_from_restarting_speech() -> None:
    seen = play("explicit_pause")
    assert seen["during"] == [{"pause": True}]
    assert seen["messages"] == [{"pause": True}, {"resume": True}]
