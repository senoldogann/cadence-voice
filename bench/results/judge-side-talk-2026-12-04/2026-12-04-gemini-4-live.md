# cadence-bench v1 scorecard

- Date: 2026-12-04
- Model: `gemini-4-live`
- Machine: Darwin 25.6.0 arm64, Apple M4, 16 GB RAM, load 12.3
- Mode: full, 3 repetition(s) per scene
- Sessions: 6, minutes of sessions: 4.7
- Scenes: tr-side-talk, en-side-talk

Times are p50 / p95. Counts are k of n. Lower is better except where marked (higher).

## en

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | n/a | n/a | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | n/a | n/a | measured |
| Barge-in: first word to the voice ducking | n/a | n/a | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | n/a | 0/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | n/a | 0/6 | measured |
| Longest silence during an 8 s tool | n/a | n/a | measured: tool call to the first sound after its result (page murmur not simulated) |
| Longest silence during a tool, page murmur included (simulated) | n/a | n/a | simulated: the page's work murmur and playback cushion replayed from its JavaScript constants (bench/heard.py) |
| User stops -> reply first audio | n/a | 1063 / 1443 ms (n=6) | measured |
| User stops -> reply first audio heard, cushion included (simulated) | n/a | 1099 / 1479 ms (n=6) | simulated: the page's playback cushion (worklets.js) replayed on the measured audio |
| User stops -> first sound (listening sound when due) | n/a | 261 / 1460 ms (n=6) | simulated: the page's listening-sound rule replayed, chance roll skipped |

## tr

| Metric | Cadence off | Cadence on | How |
|---|---|---|---|
| False cut-in on noises | n/a | n/a | measured: `stop` at the WebSocket |
| Noise paused the voice (audible stutter, no cut) | n/a | n/a | measured: the gate paused the page (`held`), Cadence on only |
| Cut in at a 0.6 s mid-sentence pause | n/a | n/a | measured |
| Cut in at a 1.0 s mid-sentence pause | n/a | n/a | measured |
| Barge-in: first word to the voice ducking | n/a | n/a | measured at the WebSocket (no sound card) |
| Goes on after a short "evet" / "hı hı" (higher) | n/a | n/a | measured: no `stop`, the voice plays on |
| Side talk answered | n/a | 0/6 | measured: agent audio in 6 s |
| Lines for the agent left unanswered | n/a | 0/6 | measured |
| Longest silence during an 8 s tool | n/a | n/a | measured: tool call to the first sound after its result (page murmur not simulated) |
| Longest silence during a tool, page murmur included (simulated) | n/a | n/a | simulated: the page's work murmur and playback cushion replayed from its JavaScript constants (bench/heard.py) |
| User stops -> reply first audio | n/a | 1086 / 1523 ms (n=6) | measured |
| User stops -> reply first audio heard, cushion included (simulated) | n/a | 1098 / 1541 ms (n=6) | simulated: the page's playback cushion (worklets.js) replayed on the measured audio |
| User stops -> first sound (listening sound when due) | n/a | 261 / 1158 ms (n=6) | simulated: the page's listening-sound rule replayed, chance roll skipped |

Cadence off is the same model through a bare bridge: Google's turn detection, no speech gate, no listening sounds, no system instruction. A virtual microphone (macOS voices, ESC-50 noises) plays the user; no room, no echo.
