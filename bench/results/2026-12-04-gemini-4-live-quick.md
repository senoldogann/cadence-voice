# cadence-bench v1 scorecard

- Date: 2026-12-04
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 4.3
- Mode: quick, 1 repetition(s) per scene
- Sessions: 12, minutes of sessions: 4.3
- Scenes: tr-noise-cough, tr-midpause-1000, tr-barge-in, tr-yield-evet, tr-side-talk, tr-work
- Note: after this run, the city in tr-work's prompt and its canned tool lines was changed to Ankara; nothing else in the scene changed.

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | 0/1 | 0/1 | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only; row added after this run, not recorded in it |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | 0/1 | 0/1 | measured |
| Barge-in: first word to the voice ducking | 231 / 231 ms (n=1) | 181 / 181 ms (n=1) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | 0/1 | 1/1 | measured: no `stop`, the voice plays on |
| Side talk answered | 0/2 | 0/2 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | 0/2 | 0/2 | measured |
| Longest silence during an 8 s tool | 8600 / 8600 ms (n=1) | 3640 / 3640 ms (n=1) | measured: tool call to the first sound after its result (page murmur not simulated) |
| User stops -> reply first audio | 1109 / 1308 ms (n=6) | 967 / 1426 ms (n=6) | measured |
| User stops -> first sound (listening sound when due) | 1119 / 1320 ms (n=6) | 240 / 1441 ms (n=6) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
