# cadence-bench v1 scorecard

- Date: 2026-12-14
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 3.3
- Mode: full, 1 repetition(s) per scene
- Sessions: 8, minutes of sessions: 2.5
- Scenes: en-noise-cough, en-midpause-1000, en-barge-in, en-side-talk

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## en

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | 0/1 | 0/1 | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | 0/1 | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | 0/1 | 0/1 | measured |
| Barge-in: first word to the voice ducking | 226 / 226 ms (n=1) | 160 / 160 ms (n=1) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | 0/2 | 2/2 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | 0/2 | 0/2 | measured |
| Longest silence during an 8 s tool | n/a | n/a | measured: tool call to the first sound after its result (page murmur not simulated) |
| Longest silence during a tool, page murmur included (simulated) | n/a | n/a | simulated: the page's work murmur and playback cushion replayed from its JavaScript constants (bench/heard.py) |
| User stops -> reply first audio | 1176 / 1288 ms (n=5) | 1248 / 1369 ms (n=5) | measured |
| User stops -> reply first audio heard, cushion included (simulated) | 1200 / 1318 ms (n=5) | 1259 / 1400 ms (n=5) | simulated: the page's playback cushion (worklets.js) replayed on the measured audio |
| User stops -> first sound (listening sound when due) | 1178 / 1300 ms (n=5) | 240 / 1381 ms (n=5) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
