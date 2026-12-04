# cadence-bench v1 scorecard

- Date: 2026-12-04
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 7.0
- Mode: full, 3 repetition(s) per scene
- Sessions: 6, minutes of sessions: 3.8
- Scenes: tr-side-talk, tr-work

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | n/a | n/a | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | n/a | n/a | measured |
| Barge-in: first word to the voice ducking | n/a | n/a | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | n/a | 1/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | n/a | 0/6 | measured |
| Longest silence during an 8 s tool | n/a | 1500 / 1540 ms (n=3) | measured: tool call to the first sound after its result (page murmur not simulated) |
| User stops -> reply first audio | n/a | 1106 / 1248 ms (n=6) | measured |
| User stops -> first sound (listening sound when due) | n/a | 260 / 1100 ms (n=6) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
