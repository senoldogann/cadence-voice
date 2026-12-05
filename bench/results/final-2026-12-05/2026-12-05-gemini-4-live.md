# cadence-bench v1 scorecard

- Date: 2026-12-05
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 6.9
- Mode: full, 3 repetition(s) per scene
- Sessions: 72, minutes of sessions: 20.1
- Scenes: tr-noise-cough, tr-noise-sneeze, tr-noise-click, tr-noise-keyboard, tr-noise-knock, tr-midpause-600, tr-midpause-1000, tr-barge-in, tr-yield-evet, tr-yield-hihi, tr-side-talk, tr-work

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | 0/15 | 0/15 | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | 0/15 | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | 0/3 | 0/3 | measured |
| Cut in at a 1.0 s mid-sentence pause | 1/3 | 1/3 | measured |
| Barge-in: first word to the voice ducking | 220 / 226 ms (n=3) | 162 / 183 ms (n=3) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | 0/6 | 6/6 | measured: no `stop`, the voice plays on |
| Side talk answered | 3/6 | 1/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | 0/6 | 0/6 | measured |
| Longest silence during an 8 s tool | 8600 / 8620 ms (n=3) | 1580 / 1680 ms (n=3) | measured: tool call to the first sound after its result (page murmur not simulated) |
| Longest silence during a tool, page murmur included (simulated) | 8600 / 8620 ms (n=3) | 1580 / 1680 ms (n=3) | simulated: the page's work murmur and playback cushion replayed from its JavaScript constants (bench/heard.py) |
| User stops -> reply first audio | 1141 / 1447 ms (n=35) | 1144 / 1409 ms (n=35) | measured |
| User stops -> reply first audio heard, cushion included (simulated) | 1158 / 1460 ms (n=35) | 1159 / 1418 ms (n=35) | simulated: the page's playback cushion (worklets.js) replayed on the measured audio |
| User stops -> first sound (listening sound when due) | 1158 / 1460 ms (n=35) | 240 / 1360 ms (n=35) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
