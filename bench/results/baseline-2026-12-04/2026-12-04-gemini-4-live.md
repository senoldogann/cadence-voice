# cadence-bench v1 scorecard

- Date: 2026-12-04
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 5.7
- Mode: full, 3 repetition(s) per scene
- Sessions: 72, minutes of sessions: 19.2
- Scenes: tr-noise-cough, tr-noise-sneeze, tr-noise-click, tr-noise-keyboard, tr-noise-knock, tr-midpause-600, tr-midpause-1000, tr-barge-in, tr-yield-evet, tr-yield-hihi, tr-side-talk, tr-work

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | 0/15 | 0/15 | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | 0/15 | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | 0/3 | 1/3 | measured |
| Cut in at a 1.0 s mid-sentence pause | 1/3 | 1/3 | measured |
| Barge-in: first word to the voice ducking | 238 / 430 ms (n=3) | 184 / 202 ms (n=3) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | 0/6 | 6/6 | measured: no `stop`, the voice plays on |
| Side talk answered | 1/6 | 1/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | 1/6 | 0/6 | measured |
| Longest silence during an 8 s tool | 8520 / 8680 ms (n=3) | 3200 / 3220 ms (n=3) | measured: tool call to the first sound after its result (page murmur not simulated) |
| User stops -> reply first audio | 1070 / 1328 ms (n=34) | 1052 / 1459 ms (n=34) | measured |
| User stops -> first sound (listening sound when due) | 1080 / 1340 ms (n=34) | 240 / 1179 ms (n=34) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
