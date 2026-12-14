# cadence-bench v1 scorecard

- Date: 2026-12-14
- Model: `local`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 4.3
- Mode: quick, 1 repetition(s) per scene
- Sessions: 5, minutes of sessions: 1.7
- Scenes: tr-noise-cough, tr-midpause-1000, tr-barge-in, tr-yield-evet, tr-side-talk

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## tr

| Metric | Cadence local | How |
|---|---|---|
| False cut-in on noises | 0/1 | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | 0/1 | measured: the gate paused the page (`held`), Cadence arms only (on, local) |
| Cut in at a 0.6 s mid-sentence pause | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | 0/1 | measured |
| Barge-in: first word to the voice ducking | 101 / 101 ms (n=1) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | 1/1 | measured: no `stop`, the voice plays on |
| Side talk answered | 0/2 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | 0/2 | measured |
| Longest silence during an 8 s tool | not measured | measured: tool call to the first sound after its result (page murmur not simulated) |
| Longest silence during a tool, page murmur included (simulated) | not measured | simulated: the page's work murmur and playback cushion replayed from its JavaScript constants (bench/heard.py) |
| User stops -> reply first audio | 1227 / 1424 ms (n=6) | measured |
| User stops -> reply first audio heard, cushion included (simulated) | 1238 / 1440 ms (n=6) | simulated: the page's playback cushion (worklets.js) replayed on the measured audio |
| User stops -> first sound (listening sound when due) | 1238 / 1440 ms (n=6) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence local is not measured on the `work` scenes (the on-device engine has no tool handler yet): its tool rows read "not measured", they are not zero.

Cadence local is the free on-device engine (`VoiceAgent.local`: Apple dictation, Gemma 3 4B on MLX, Pocket TTS): no key, nothing leaves this Mac.

A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
