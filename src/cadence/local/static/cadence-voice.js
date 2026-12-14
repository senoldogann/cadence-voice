// Cadence voice client: the browser half of a Cadence voice session, with no UI of its own.
//
//   <script src="/voice/static/cadence-voice.js"></script>
//   const voice = CadenceVoice({ onCaption: (who, text, final) => ..., onState: (s) => ... });
//   button.onclick = () => voice.start();   // a user gesture: the browser asks for the microphone
//
// Options (all optional):
//   url        the session's WebSocket; default: `ws` next to the folder this script came from
//              (a server mounted at /voice/ serves the script at /voice/static/, the socket at /voice/ws)
//   voice      a voice the server offers (VoiceAgent.voices), '' for the server's default
//   muted      play nothing (benchmarks)
//   firstMessage  a string, or a function returning a string (sync or async): the first text
//              frame, sent right after open, before hello and before any audio. A one-time
//              ticket should be a function, because setVoice() opens a new socket and asks
//              again. A throw rejects start() and sends nothing. Leave it unset and the first
//              frame is hello, as before. The ticket must never go in the URL.
//   onState(state)                 'listening', 'thinking', 'speaking', ... as the server says
//   onCaption(who, text, final)    who is 'user' or 'agent'; a line grows until final
//   onLevel(level)                 the speaker level 0..1, every 100 ms (a meter, a mouth)
//   onClose()                      the server closed a session that was up (not on stop() or
//                                  setVoice(); a close before that rejects start())
// Methods: start(), setVoice(name), stop().
//
// Echo filter and barge-in. Without headphones the agent's own voice comes back into the
// microphone. While it speaks (and 300 ms after, the room's tail) the client compares each 20 ms
// microphone frame with what the speakers played in the last 300 ms, learns how much leaks back
// (`coupling`) and sends silence unless the microphone is clearly louder than that leak. Whether
// a sound is a person at all (not a cough, a click, a knock) is the server's speech gate
// (speech_gate.py, Silero VAD): the model hears nothing until it is sure. When it opens while the
// agent speaks, the voice pauses (60 ms fade, nothing dropped). The server then says `stop` (a
// real turn) or `resume` (a "hı hı" or a cough: the voice steps back to the last word gap and goes
// on). An explicit `pause` waits for a decision. Otherwise resumeMs() of quiet brings the voice
// back after 2.5 s as a safety net
// when the server decides, 0.7 s when Google does (it only ever says `stop`).
(function (global) {
'use strict';

const SCRIPT_SRC = (document.currentScript && document.currentScript.src) || location.href;
const TAIL_MS = 300, ECHO_MARGIN = 2.5;
const SILENCE = new Int16Array(320).buffer;

// Dead air while the host works. A tool can take 10 s; a person does not sit in silence that
// long. While the server says a task runs and nothing has played for 1.3 s, one think sound
// ("hmm") in the answering voice, two a task at most, 2.5 s apart, never the same sound twice
// in a row; the host's own status lines come from the server as speech. Simulated on the bench
// (2026-12-05, tr-work, bench/heard.py): the longest silence heard during an 8 s tool 1300 ms
// against 1500 ms of measured silence; with the earlier 2.5 s / 8 s the murmur never shortened it.
const WORK_QUIET_MS = 1300, WORK_MURMUR_GAP_MS = 2500, WORK_MURMURS = 2;
// The server hands the model a progress line after 0.6 s of quiet (`progress`), and the model
// speaks it about 1 s later: no murmur for this long after one, so a "hmm" never plays just
// before the model's own words and pushes them back.
const PROGRESS_HOLD_MS = 1500;

// Listening sounds. Gemini Live answers ~0.95 s after the user stops, whatever the settings; a
// person makes a small sound within a quarter second. When the user has spoken for a while and
// goes quiet for 240 ms while the agent is silent, the client may play a short sound recorded in
// the answering voice (local/make_ack_clips.py); the answer queues right behind it. Which sound
// follows the Spoken Turkish Corpus (Aytaç-Demirçivi & Işık-Güler 2023) and what makes fillers
// sound fake in synthetic speech (Betz 2015, Matsunaga 2022: an invariant or misplaced filler
// hurts more than silence):
// - after a question ("...mi?", "neden", "nasıl") a *think* sound: hmm, hımm (60 %);
// - after the user tells something a *continuer*: hı hı, hı, hıı, haa (55 %);
// - never the same sound twice in a row, never two within 4 s (listeners in the corpus give
//   about two a minute), never after a short turn (< 0.7 s, Ward & Tsukahara's floor).
const ACK_AFTER_MS = 240, MIN_TURN_MS = 700, ACK_GAP_MS = 4000;
const ACK_CHANCE = { think: 0.6, continue: 0.55 };
// The words weighed (question words, who is being called, the assistant's name) are the
// server's: LiveCopy.listening, sent as a `listening` message when a session starts. Until then,
// and for a language without rules, nothing counts as a question or as a call.
const NO_RULES = { locale: 'en', names: [], calls_other: '', question_words: [], question_suffix: '' };
function compileRules(rules = NO_RULES) {
  try {
    return compile(rules);
  } catch (error) { // a pattern this browser cannot read: no rules rather than a broken session
    console.warn('cadence-voice: listening rules ignored:', error);
    return compile(NO_RULES);
  }
}
function compile(rules) {
  const never = /(?!)/u;
  const locale = rules.locale || 'en';
  const lower = (word) => word.toLocaleLowerCase(locale); // lines are compared lower-cased
  const escape = (word) => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return {
    locale,
    names: rules.names && rules.names.length
      ? new RegExp('(^|[^\\p{L}])(' + rules.names.map(lower).map(escape).join('|') + ')([^\\p{L}]|$)', 'u') : never,
    callsOther: rules.calls_other ? new RegExp(rules.calls_other, 'u') : never,
    questionWords: new Set((rules.question_words || []).map(lower)),
    questionSuffix: rules.question_suffix ? new RegExp(rules.question_suffix, 'u') : never,
  };
}
function isQuestion(text, rules) { // the last few words decide
  const words = text.toLocaleLowerCase(rules.locale).split(/\s+/).filter(Boolean).slice(-4);
  if (words.some((w) => w.includes('?'))) return true;
  return words.map((w) => w.replace(/[^\p{L}']/gu, ''))
    .some((w) => rules.questionSuffix.test(w) || rules.questionWords.has(w));
}
// A "hı hı" is for someone you are talking with. The user also talks to people in the room (a
// child, a phone call), and the agent keeps out of that (the persona says so), so the client
// only backchannels while the two are in a conversation: the agent spoke in the last
// ENGAGED_MS, or the user named it. A line that opens by calling someone else gets none. Naming
// the agent always wins.
const ENGAGED_MS = 15000;
function ackAllowed(now, lastDotAudioAt, text, rules) {
  const said = (text || '').toLocaleLowerCase(rules.locale).trim();
  if (!/\p{L}/u.test(said)) return false; // no guess before the first transcript
  if (rules.names.test(said)) return true;
  if (rules.callsOther.test(said.replace(/^[^\p{L}]+/u, ''))) return false;
  return lastDotAudioAt > 0 && now - lastDotAudioAt < ENGAGED_MS;
}
function pickAck(acks, kind, last, random = Math.random) {
  const pool = acks.filter((a) => a.kind === kind && a.sound !== last);
  const from = pool.length ? pool : acks.filter((a) => a.kind === kind);
  return from.length ? from[Math.floor(random() * from.length)] : null;
}

function socketUrl(assets) {
  const url = new URL('../ws', assets);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url.href;
}

function CadenceVoice(options = {}) {
  const assets = new URL('.', SCRIPT_SRC).href; // worklets.js and acks/ sit next to this script
  const baseUrl = options.url || socketUrl(assets);
  const on = (name, ...args) => { const f = options[name]; if (typeof f === 'function') f(...args); };
  let voice = options.voice || '';
  // `run` counts starts and stops: an await that comes back to an older run (stop() was called
  // meanwhile, or a new start) releases what it got instead of using it.
  let run = 0, starting = null;
  let ws, ctx, player, stream, speechId;
  let pending; // a socket whose first frame is not sent yet; stop() closes it so it cannot leak
  let playerBusy, held, holdTimer, floor, coupling, gateOpen, lastPlayAt, ownTurns;
  let spoken; // [time, speaker level] over the last 300 ms
  // The client's own sounds (listening and work clips) are not the agent speaking: the server
  // must not take the user's next words for a cut-in over them.
  let clipStart, clipEnd, working, workMurmurs, lastWorkSoundAt, lastProgressAt;
  let acks, ackedThisTurn, spokeFrom, lastLoud, lastAudioAt, lastAckAt, lastAckSound, userText;
  let rules;
  function reset() { // everything a session learned; a new start begins from scratch
    clearTimeout(holdTimer);
    speechId = 0;
    playerBusy = false; held = false; holdTimer = 0; floor = 0.005;
    coupling = 0.5; gateOpen = false; lastPlayAt = -1e9; ownTurns = false;
    spoken = [];
    clipStart = 0; clipEnd = 0; working = false; workMurmurs = 0; lastWorkSoundAt = 0; lastProgressAt = -1e9;
    acks = []; ackedThisTurn = false; spokeFrom = 0; lastLoud = 0; lastAudioAt = -1e9;
    lastAckAt = -1e9; lastAckSound = ''; userText = '';
    rules = compileRules();
  }
  reset();
  const resumeMs = () => (ownTurns ? 2500 : 700);

  function playClip(clip) {
    clipStart = performance.now();
    clipEnd = clipStart + 150 + clip.pcm.byteLength / 48;
    player.port.postMessage({ pcm: clip.pcm.slice(0) });
  }
  function noteSpeaker(levelNow) {
    const now = performance.now();
    spoken.push([now, levelNow]);
    while (spoken.length && now - spoken[0][0] > 300) spoken.shift();
    if (levelNow > 0.002) lastPlayAt = now;
  }
  function speakerLevel() { return spoken.reduce((top, entry) => Math.max(top, entry[1]), 0); }
  function micFrame(buffer) {
    const samples = new Int16Array(buffer);
    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
    const rms = Math.sqrt(sum / samples.length) / 32768;
    const echoing = (playerBusy && !held) || performance.now() - lastPlayAt < TAIL_MS;
    const speaker = speakerLevel();
    const echo = coupling * speaker;
    const threshold = Math.max(0.015, floor * 3, echoing ? echo * ECHO_MARGIN : 0);
    const talking = rms >= threshold;
    if (echoing && speaker > 0.005) { // learn the leak: quickly from quiet frames, slowly otherwise
      const ratio = Math.min(1, rms / speaker);
      coupling += (ratio - coupling) * (talking ? 0.003 : 0.05);
    }
    if (!talking && !echoing) floor += (rms - floor) * 0.02;
    maybeAck(talking && gateOpen);
    maybeWorkMurmur();
    if (gateOpen && talking && held) { clearTimeout(holdTimer); holdTimer = setTimeout(resumeVoice, resumeMs()); }
    // Under the agent's own voice only what is clearly louder than the leak goes on; the
    // server's speech gate decides from there whether it is a person.
    return [echoing && !talking ? SILENCE : buffer];
  }
  // The server's speech gate heard a person start (open) or stop talking.
  function onGate(open) {
    gateOpen = open;
    if (!open) return;
    // our own "hı hı" alone in the queue: just drop it (an answer queued behind it is the
    // server's to stop or resume)
    if (playerBusy && performance.now() < clipEnd && lastAudioAt < clipStart) { player.port.postMessage({ stop: true }); return; }
    if (playerBusy && !held) { held = true; player.port.postMessage({ pause: true }); }
    clearTimeout(holdTimer);
    if (held) holdTimer = setTimeout(resumeVoice, resumeMs());
  }
  function resumeVoice() { if (!held) return; held = false; player.port.postMessage({ resume: true }); }

  function maybeWorkMurmur() {
    if (!working || playerBusy || gateOpen || !acks.length || workMurmurs >= WORK_MURMURS) return;
    const now = performance.now();
    if (now - Math.max(lastAudioAt, lastPlayAt) < WORK_QUIET_MS || now - lastWorkSoundAt < WORK_MURMUR_GAP_MS) return;
    if (now - lastProgressAt < PROGRESS_HOLD_MS) return; // the model's own line is on its way
    const clip = pickAck(acks, 'think', lastAckSound);
    if (!clip) return;
    workMurmurs += 1; lastWorkSoundAt = now; lastAckAt = now; lastAckSound = clip.sound;
    playClip(clip);
  }

  async function loadAcks(folder) {
    const base = assets + 'acks/' + encodeURIComponent(folder || 'default') + '/';
    const entries = await (await fetch(base + 'index.json')).json();
    acks = await Promise.all(entries.map(async (e) => ({ ...e, pcm: await (await fetch(base + e.file)).arrayBuffer() })));
  }
  function maybeAck(loudNow) {
    const now = performance.now();
    if (loudNow) {
      if (!spokeFrom || now - lastLoud > 1500) { spokeFrom = now; userText = ''; } // a new line
      lastLoud = now;
      return;
    }
    if (!acks.length || ackedThisTurn || !spokeFrom || held) return;
    const quiet = now - lastLoud;
    if (quiet < ACK_AFTER_MS || quiet > ACK_AFTER_MS + 100) return;
    if (lastLoud - spokeFrom < MIN_TURN_MS || playerBusy || now - lastAudioAt < 500) return;
    if (now - lastAckAt < ACK_GAP_MS || !ackAllowed(now, lastAudioAt, userText, rules)) return;
    ackedThisTurn = true;
    const kind = isQuestion(userText, rules) ? 'think' : 'continue';
    if (Math.random() > ACK_CHANCE[kind]) return;
    const clip = pickAck(acks, kind, lastAckSound);
    if (!clip) return;
    lastAckAt = now; lastAckSound = clip.sound;
    playClip(clip);
  }

  // Starts once; a second call while starting waits for the first. A failed start (no
  // microphone permission, server down) releases everything, so start() can be tried again.
  function start() {
    if (starting) return starting;
    const attempt = begin().catch((error) => {
      if (starting === attempt) starting = null;
      throw error;
    });
    starting = attempt;
    return attempt;
  }

  async function begin() {
    const mine = ++run;
    try {
      await open(mine);
    } catch (error) {
      if (mine === run) release(); // a newer start or a stop() owns the rest
      throw error;
    }
  }

  async function open(mine) {
    const current = () => { if (mine !== run) throw new Error('stopped'); };
    reset();
    ctx = new AudioContext({ latencyHint: 'interactive' });
    await ctx.audioWorklet.addModule(assets + 'worklets.js');
    current();
    player = new AudioWorkletNode(ctx, 'speaker-player', { numberOfInputs: 0, outputChannelCount: [1] });
    const gain = ctx.createGain();
    gain.gain.value = options.muted ? 0 : 1;
    player.connect(gain).connect(ctx.destination);
    let reports = 0;
    player.port.onmessage = (event) => {
      playerBusy = event.data.queued > 0 || event.data.level > 0.001;
      noteSpeaker(event.data.level);
      if (++reports % 5) return; // the rest every 100 ms
      on('onLevel', event.data.level);
      if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'played', id: speechId, ms: event.data.playedMs, underruns: event.data.underruns, rewinds: event.data.rewinds, queuedMs: event.data.queuedMs, busy: playerBusy && performance.now() > clipEnd, cushionMs: event.data.cushionMs, gate: gateOpen, coupling }));
    };

    await connect();
    current();

    // The microphone, with the browser's own echo cancellation and noise suppression.
    const got = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 },
    });
    if (mine !== run) { got.getTracks().forEach((track) => track.stop()); throw new Error('stopped'); }
    stream = got;
    const mic = new AudioWorkletNode(ctx, 'mic-capture');
    mic.port.onmessage = (event) => {
      for (const frame of micFrame(event.data)) if (ws && ws.readyState === 1) ws.send(frame);
    };
    const silent = ctx.createGain(); // keeps the capture node in the audio graph; it plays nothing
    silent.gain.value = 0;
    ctx.createMediaStreamSource(stream).connect(mic).connect(silent).connect(ctx.destination);
  }

  // The host's first frame, or null when the option is unset (the first frame stays hello).
  async function openingText() {
    const source = options.firstMessage;
    if (source == null) return null;
    const value = typeof source === 'function' ? await source() : source;
    if (typeof value !== 'string') throw new Error('firstMessage must return a string');
    return value;
  }

  // One WebSocket per voice. Switching the voice opens a new one (a new model session in that
  // voice); the sound card and the microphone stay as they are.
  async function connect() {
    const mine = run;
    const url = new URL(baseUrl);
    if (voice) url.searchParams.set('voice', voice);
    const socket = new WebSocket(url.href);
    socket.binaryType = 'arraybuffer';
    pending = socket; // published as `ws` only after the ticket, so no audio frame can precede it
    let dropped = false;
    try {
      await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = () => reject(new Error('the voice server did not answer')); });
      if (mine !== run) throw new Error('stopped');
      // A close before the socket is the live session rejects start(); it is not onClose.
      socket.onclose = () => {
        dropped = true;
        if (socket !== ws) return; // replaced on purpose by a voice switch, or stop()
        on('onClose');
      };
      const ticket = await openingText();
      if (mine !== run) throw new Error('stopped');
      if (dropped || socket.readyState !== 1) throw new Error('the voice server closed the session');
      if (ticket !== null) socket.send(ticket);
      if (dropped || socket.readyState !== 1) throw new Error('the voice server closed the session');
    } catch (error) {
      if (pending === socket) pending = null;
      if (socket.readyState === 1) socket.close();
      throw error;
    }
    pending = null;
    socket.onmessage = (event) => {
      if (socket !== ws) return;
      if (event.data instanceof ArrayBuffer) {
        lastAudioAt = performance.now();
        player.port.postMessage({ pcm: event.data }, [event.data]);
        return;
      }
      const message = JSON.parse(event.data);
      if (message.type === 'turns') ownTurns = message.own;
      if (message.type === 'acks') loadAcks(message.folder).catch(() => {});
      if (message.type === 'listening') rules = compileRules(message);
      if (message.type === 'gate') onGate(message.open);
      if (message.type === 'working') { working = message.on; if (working) { workMurmurs = 0; lastWorkSoundAt = 0; } }
      if (message.type === 'progress') lastProgressAt = performance.now();
      if (message.type === 'speech' && message.phase === 'start') { ackedThisTurn = false; spokeFrom = 0; userText = ''; }
      if (message.type === 'pause') {
        // An explicit wait outlives the noise timer and any further microphone frames.
        clearTimeout(holdTimer);
        gateOpen = false;
        if (!held) { held = true; player.port.postMessage({ pause: true }); }
      }
      if (message.type === 'resume') { clearTimeout(holdTimer); resumeVoice(); }
      if (message.type === 'stop') { clearTimeout(holdTimer); held = false; player.port.postMessage({ stop: true }); }
      else if (message.type === 'speech' && message.phase === 'start') speechId = message.id;
      else if (message.type === 'state') on('onState', message.state);
      else if (message.type === 'caption') {
        if (message.who === 'user') userText = message.text;
        on('onCaption', message.who, message.text, message.final);
      }
    };
    const old = ws;
    ws = socket;
    acks = [];
    ws.send(JSON.stringify({ type: 'hello' }));
    if (old) old.close();
  }

  // A new model session in another voice; before start() it only picks the voice.
  async function setVoice(name) {
    voice = name || '';
    if (starting) await starting.catch(() => {}); // a start in flight opens in the old voice
    if (!ws) return;
    clearTimeout(holdTimer);
    held = false; gateOpen = false;
    player.port.postMessage({ stop: true });
    await connect();
  }

  function release() {
    const socket = ws, opening = pending, audio = ctx, mic = stream;
    ws = pending = ctx = player = stream = undefined;
    if (socket) socket.close(); // its onclose sees ws changed: no onClose for our own stop
    if (opening && opening !== socket) opening.close();
    if (mic) mic.getTracks().forEach((track) => track.stop());
    if (audio) audio.close();
    reset();
  }

  // Ends the session at any time, also while start() still waits for the microphone.
  function stop() {
    run += 1;
    starting = null;
    release();
  }

  return { start, setVoice, stop, get voice() { return voice; } };
}

CadenceVoice.compileRules = compileRules;
CadenceVoice.isQuestion = isQuestion;
CadenceVoice.ackAllowed = ackAllowed;
global.CadenceVoice = CadenceVoice;
})(typeof window !== 'undefined' ? window : globalThis);
