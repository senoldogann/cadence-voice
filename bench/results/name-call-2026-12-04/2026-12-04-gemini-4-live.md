# cadence-bench v1 scorecard

- Date: 2026-12-04
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 3.1
- Mode: full, 3 repetition(s) per scene
- Sessions: 21, minutes of sessions: 8.5
- Scenes: tr-barge-in, tr-side-talk, tr-work, en-midpause-600, en-midpause-1000, en-barge-in, en-side-talk

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## en

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | n/a | n/a | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | 0/3 | measured |
| Cut in at a 1.0 s mid-sentence pause | n/a | 1/3 | measured |
| Barge-in: first word to the voice ducking | n/a | 163 / 183 ms (n=3) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | n/a | 0/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | n/a | 0/6 | measured |
| Longest silence during an 8 s tool | n/a | n/a | measured: tool call to the first sound after its result (page murmur not simulated) |
| User stops -> reply first audio | n/a | 1145 / 1781 ms (n=13) | measured |
| User stops -> first sound (listening sound when due) | n/a | 959 / 1798 ms (n=13) | simulated: the page's listening-sound rule replayed, chance roll skipped |

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | n/a | n/a | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | n/a | n/a | measured |
| Barge-in: first word to the voice ducking | n/a | 181 / 200 ms (n=3) | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | n/a | 0/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | n/a | 0/6 | measured |
| Longest silence during an 8 s tool | n/a | 1320 / 1440 ms (n=3) | measured: tool call to the first sound after its result (page murmur not simulated) |
| User stops -> reply first audio | n/a | 1079 / 1235 ms (n=9) | measured |
| User stops -> first sound (listening sound when due) | n/a | 241 / 1158 ms (n=9) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
