// Two AudioWorklet processors for the local voice page.
//
// mic-capture:    microphone -> 16 kHz mono s16le frames of 20 ms, posted to the page.
// speaker-player: 24 kHz mono s16le chunks from the server -> the speakers, with a queue that
//                 `stop` empties on the very next render quantum (about 3 ms), and a level meter
//                 the character can use for its mouth.

class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000; // 3 for a 48 kHz context
    this.sum = 0;
    this.count = 0;
    this.pending = new Int16Array(320); // 20 ms at 16 kHz
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      // box filter: the mean of `ratio` input samples is one output sample (enough for speech)
      this.sum += channel[i];
      this.count += 1;
      if (this.count >= this.ratio) {
        const value = Math.max(-1, Math.min(1, this.sum / this.count));
        this.pending[this.filled++] = value < 0 ? value * 32768 : value * 32767;
        this.sum = 0;
        this.count = 0;
        if (this.filled === this.pending.length) {
          const frame = this.pending.slice();
          this.port.postMessage(frame.buffer, [frame.buffer]);
          this.filled = 0;
        }
      }
    }
    return true;
  }
}

class SpeakerPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = 24000 / sampleRate; // input samples per output sample
    this.queue = []; // Float32Array chunks
    this.offset = 0; // read position inside queue[0], fractional
    this.playedSamples = 0; // output samples that carried speech
    this.sinceReport = 0;
    this.energy = 0;
    // Adaptive jitter buffer. Gemini streams about as fast as it speaks, so a network hiccup
    // empties a short queue and the voice breaks with a click ("tıp"). Playback starts once
    // `cushion` is queued (or after waiting that long, for a short clip). A dry spell in the
    // middle of an answer (new audio within 400 ms of running dry) grows the cushion by 50 ms,
    // up to 300 ms, so a bad connection costs a little delay once instead of a break per hiccup.
    this.cushion = 2400; // input samples (24 kHz): 100 ms
    this.queuedSamples = 0; // input samples (24 kHz) waiting
    this.playing = false;
    this.waitingSince = 0;
    this.dryAt = -1;
    this.underruns = 0;
    // Edges: the first 5 ms after a start fade in and the last 5 ms before the queue runs dry
    // fade out, so neither a start nor a dry spell is a step from a sample to silence.
    this.edgeIn = 1;
    this.edgeSamples = 120; // 5 ms at 24 kHz
    // Yielding, as a person does it. When a voice comes in under Dot's, `pause` fades Dot out
    // over 60 ms and holds the queue where it is (nothing is lost). `stop` (it was a turn) drops
    // the rest after a 120 ms fade. `resume` (it was a "hı hı" or a cough) does not pick up
    // mid-syllable: it steps back to the last gap between words in what was just played (up to
    // 0.8 s back, at least the 100 ms that faded out) and fades in over 40 ms from there, the
    // way a speaker repeats the word that was talked over.
    this.gain = 1;
    this.target = 1;
    this.stopPending = false;
    this.paused = false;
    this.fadeOutStep = 1 / (0.06 * sampleRate);
    this.fadeInStep = 1 / (0.04 * sampleRate);
    this.played = []; // the last ~1 s of chunks played, for stepping back on `resume`
    this.playedSamples24 = 0;
    this.rewinds = 0;
    this.sinceLevel = 0;
    this.levelEnergy = 0;
    this.port.onmessage = (event) => {
      const data = event.data;
      if (data.pause) {
        this.fadeOutStep = 1 / (0.06 * sampleRate);
        this.target = 0;
        this.paused = true;
      } else if (data.resume) {
        if (!this.stopPending && this.paused) this.rewind();
        if (!this.stopPending) { this.target = 1; this.paused = false; }
      } else if (data.stop) {
        this.paused = false;
        if (this.playing && this.gain > 0) {
          this.fadeOutStep = 1 / (0.12 * sampleRate);
          this.target = 0; // trail off (already done if the page paused first)
          this.stopPending = true; // then drop the rest
        } else {
          this.clear();
        }
      } else if (data.pcm) {
        if (this.stopPending) return; // audio of the answer that was cut
        const ints = new Int16Array(data.pcm);
        const floats = new Float32Array(ints.length);
        for (let i = 0; i < ints.length; i++) floats[i] = ints[i] / 32768;
        if (this.queuedSamples === 0 && !this.playing) {
          this.waitingSince = currentTime;
          if (this.dryAt >= 0 && currentTime - this.dryAt < 0.4) {
            this.underruns += 1;
            this.cushion = Math.min(7200, this.cushion + 1200);
          }
          this.dryAt = -1;
        }
        this.queue.push(floats);
        this.queuedSamples += floats.length;
      }
    };
  }

  clear() {
    this.queue = [];
    this.offset = 0;
    this.queuedSamples = 0;
    this.playing = false;
    this.target = 1;
    this.stopPending = false;
    this.paused = false;
    this.gain = 1;
    this.dryAt = -1;
    this.played = [];
    this.playedSamples24 = 0;
    this.replay = null;
  }

  // What of the answer the user has not heard yet, in ms: the queue less a stretch being said
  // again (it was heard once already).
  unheardMs() {
    let samples = this.queuedSamples - this.offset;
    if (this.queue.length && this.queue[0] === this.replay) samples -= this.replay.length - this.offset;
    return Math.max(0, samples) / 24;
  }

  remember(chunk) { // a chunk fully played: keep the last second of them
    this.played.push(chunk);
    this.playedSamples24 += chunk.length;
    while (this.played.length > 1 && this.playedSamples24 - this.played[0].length >= 24000) {
      this.playedSamples24 -= this.played.shift().length;
    }
  }

  // Step back to the last gap between words and queue the audio from there again.
  rewind() {
    if (!this.queue.length) return; // nothing left to say: no word to say again
    const position = Math.floor(this.offset);
    const head = this.queue.length ? this.queue[0].subarray(0, position) : new Float32Array(0);
    const total = this.playedSamples24 + head.length;
    const keep = Math.min(total, 19200); // 0.8 s
    if (keep < 2400) return;
    const tail = new Float32Array(keep);
    let at = keep;
    for (const piece of [head, ...this.played.slice().reverse()]) {
      if (at <= 0) break;
      const take = Math.min(piece.length, at);
      tail.set(piece.subarray(piece.length - take), at - take);
      at -= take;
    }
    const cut = findGap(tail);
    const again = tail.slice(cut);
    if (this.queue.length) {
      this.queue[0] = this.queue[0].subarray(position);
      this.queuedSamples -= position;
    }
    this.offset = 0;
    this.queue.unshift(again);
    this.replay = again;
    this.queuedSamples += again.length;
    this.played = [];
    this.playedSamples24 = 0;
    this.playing = true;
    this.edgeIn = 1;
    this.rewinds += 1;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (this.stopPending && this.gain <= 0) this.clear();
    let energy = 0;
    if (!this.playing && this.queuedSamples > 0 &&
        (this.queuedSamples >= this.cushion ||
         currentTime - this.waitingSince >= this.cushion / 24000)) {
      this.playing = true;
      this.edgeIn = 0;
    }
    for (let i = 0; i < out.length; i++) {
      let sample = 0;
      if (this.gain > this.target) this.gain = Math.max(this.target, this.gain - this.fadeOutStep);
      else if (this.gain < this.target) this.gain = Math.min(this.target, this.gain + this.fadeInStep);
      if (this.playing && this.queue.length && this.gain > 0) {
        const chunk = this.queue[0];
        const index = Math.floor(this.offset);
        const next = index + 1 < chunk.length ? chunk[index + 1] : chunk[index];
        const fraction = this.offset - index;
        this.edgeIn = Math.min(1, this.edgeIn + this.step / this.edgeSamples);
        const edgeOut = Math.min(1, (this.queuedSamples - this.offset) / this.edgeSamples);
        const edge = Math.min(this.edgeIn, edgeOut);
        sample = (chunk[index] * (1 - fraction) + next * fraction) * this.gain * edge; // linear resampling
        this.offset += this.step;
        this.playedSamples += 1;
        if (this.offset >= chunk.length) {
          this.offset -= chunk.length;
          this.queuedSamples -= chunk.length;
          this.remember(this.queue.shift());
        }
      }
      out[i] = sample;
      energy += sample * sample;
    }
    if (this.playing && !this.queue.length) { // ran dry: wait for a cushion before going on
      this.playing = false;
      this.dryAt = currentTime;
    }
    // The level is what goes to the speakers: the page compares the microphone with it to tell
    // the user's voice from Dot's own voice coming back through the room.
    this.levelEnergy += energy;
    this.sinceReport += out.length;
    if (this.sinceReport >= sampleRate / 50) { // about every 20 ms
      this.energy = Math.sqrt(this.levelEnergy / this.sinceReport);
      this.sinceReport = 0;
      this.levelEnergy = 0;
      this.port.postMessage({ playedMs: (this.playedSamples / sampleRate) * 1000, level: this.energy,
                              queued: this.queue.length, underruns: this.underruns,
                              rewinds: this.rewinds,
                              queuedMs: this.unheardMs(),
                              cushionMs: this.cushion / 24 });
    }
    return true;
  }
}

// Where to pick up again in `tail` (24 kHz, the last ≤0.8 s played): the start of the latest
// 10 ms window quieter than a fifth of the loudest, at least 100 ms before the end (what faded
// out was half heard); with no such gap, the quietest window there is.
function findGap(tail) {
  const W = 240, windows = Math.floor(tail.length / W);
  const rms = new Float32Array(windows);
  let peak = 0;
  for (let k = 0; k < windows; k++) {
    let sum = 0;
    for (let i = k * W; i < (k + 1) * W; i++) sum += tail[i] * tail[i];
    rms[k] = Math.sqrt(sum / W);
    peak = Math.max(peak, rms[k]);
  }
  const last = windows - 10 - 1; // 100 ms back
  if (last < 0) return 0;
  let quietest = 0;
  for (let k = last; k >= 0; k--) {
    if (rms[k] < peak * 0.2) return tail.length - (windows - k) * W;
    if (rms[k] < rms[quietest]) quietest = k;
  }
  return tail.length - (windows - quietest) * W;
}
if (typeof module !== 'undefined') module.exports = { findGap };

registerProcessor('mic-capture', MicCapture);
registerProcessor('speaker-player', SpeakerPlayer);
