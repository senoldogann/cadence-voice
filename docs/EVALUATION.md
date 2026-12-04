# Evaluation

"More human" is only a claim until it is measured. Cadence measures behavior at three levels.

## 1. Replay scenarios (every commit, milliseconds, no keys)

A scenario is a timed event stream plus expectations:

```json
{
  "name": "tr_question_never_gets_backchannel",
  "locale": "tr",
  "seed": 1,
  "events": [
    {"type": "user_speech_started", "t": 0.0},
    {"type": "user_transcript", "t": 4.5, "text": "bu akşam hava nasıl olacak acaba", "final": true}
  ],
  "expect": {"counts": {"backchannel": 0}, "reasons": {"question": 1}}
}
```

`expect` understands `counts` (per action kind, an int or `[min, max]`), `functions` (the exact sequence of backchannel functions), `notes` (the exact sequence of context-note topics), `paces` (the exact sequence of announced pace classes) and `reasons` (how often each decision reason was recorded). A scenario may also set `settings` (overrides) and `backchannel_audio_ready`.

A test fails when a decision reason that the code can produce is asserted by no scenario, so a new gate cannot ship unprotected.

Run them with `make eval`. Scenarios are generated from `tools/generate_scenarios.py`; edit that file and run `make scenarios`. A test fails if the JSON drifts from the generator.

**Adding a behavior means adding the scenario first.** Write the scenario that fails, change the policy, watch it pass.

## 2. Record and replay (when something sounded wrong)

Set `CADENCE_RECORD_EVENTS_PATH=recordings/session.jsonl` and talk to the agent. Every event and every action is appended as one JSON line. Then:

```bash
uv run cadence-eval --replay recordings/session.jsonl --locale tr
```

prints what the *current* policy would have done with that conversation. To keep a case as a permanent regression test, copy its events into a scenario. Recordings contain transcripts: see the privacy section of the README.

## 3. Live latency (every call)

`ChatMessage.metrics` from LiveKit becomes one JSONL row per reply in `metrics/latency.jsonl`:

```json
{"t": 1796210012.5, "e2e_ms": 612.0, "end_of_turn_ms": 300.0, "llm_ttft_ms": 210.0, "tts_ttfb_ms": 90.0, "after_filler": false, "over_budget": false}
```

`make latency` prints p50, p95, the share of replies over budget, how many replies followed a filler, and the median of each part, so a slow call points at the stage that caused it. After a filler `e2e_ms` measures when the *answer* began; the user heard the filler earlier. The exit code is 1 when p95 exceeds the budget, which makes it usable as a deploy gate.

## 4. cadence-bench: live scenes, Cadence on and off

`cadence-bench` (`src/cadence/bench`, `make bench`, `make bench-quick`) asks the question the three levels above cannot: with a real model, does it *feel* like a person? It plays fixed scenes into two local voice servers through the real page protocol, one session at a time:

- **Cadence on**: `VoiceAgent` as a project runs it (speech gate, Smart Turn, listening sounds, soft hand-over and resume, progress lines, the copy's persona).
- **Cadence off**: the same model through a bare bridge (`cadence.bench.baseline.BareGeminiLive`): Google's own turn detection with its defaults, every microphone frame sent (no speech gate), no listening sounds, no `resume`, no system instruction, the same tool answered once with no progress lines. It keeps one guard of Cadence's bridge, which it inherits: a second tool call while one runs is answered silently with the copy's "busy" line instead of starting a second task (`GeminiLiveConversation._handle`). That can only help the bare arm (no doubled "let me look" and no second wait), so it does not inflate Cadence's lead.

A virtual page (`cadence.bench.page.FakePage`) is the user and the browser: it streams a line in real time, 20 ms per frame, plays the agent's audio at real speed, pauses on the gate and resumes or drops it as `cadence-voice.js` does, and sends the same playback reports. User lines are macOS voices (`say`, cached in `~/.cache/cadence/bench`); noises are ESC-50 clips, downloaded on the first run from a pinned commit and checked against the manifest's sha256 (CC BY-NC: never bundled). No room and no echo: this measures the pipeline and the decisions, not a microphone.

Scenes live in `src/cadence/bench/scenes_v1.json`, Turkish first and the same scenes in English. Changing a scene means a new manifest and a new `bench_version`; scores of different versions are not compared. Each scene runs 3 times per arm (`--quick`: the six Turkish scenes marked quick, once). The arms take turns on each repetition, so a slow minute on the network hits both.

| Metric | Scene | How it is taken | Kind |
|---|---|---|---|
| False cut-in on noises | a long answer; 2.5 s in, a cough, sneeze, click, keyboard or knock | the server sent `stop` within 3 s | measured |
| Noise paused the voice (Cadence on only) | the same noise scenes | the speech gate paused the page (`held`), even if it then resumed: a stutter the user hears, not a cut | measured |
| Mid-pause cut-in (0.6 / 1.0 s) | a sentence with two pauses of that length | agent audio arrived before the sentence's last frame went out | measured |
| Barge-in duck | a long answer, then "Dur dur, bir saniye..." | its first frame to the page going quiet (paused on `gate`, or `stop`), at the WebSocket: the sound card's own delay is not in it | measured |
| Yield resume | a long answer, then "Evet." / "Hı hı." | no `stop` within 3 s and the voice plays on | measured |
| Side talk answered / agent lines unanswered | two lines for the agent, two for a child in the room | agent audio within 6 s of the line's end | measured |
| Dead air during work | a request that calls the canned 8 s tool (two status lines on the way) | longest stretch with nothing playing, from the tool call to the first sound after its result; the page's own think murmur is not simulated, so Cadence's figure is an upper bound | measured |
| Reply first audio | every line said to an idle agent (not task requests) | the line's last frame to the first agent audio at the WebSocket | measured |
| Listening sound | the same turns | the line's last frame to the first sound on the page; the page's listening-sound timing rule (240 ms of quiet after at least 0.7 s of speech, nothing playing) is replayed without its chance roll and word rules, so a sound plays whenever one is due | simulated |

Times are reported as p50 / p95 (nearest rank) with n, events as k of n. A scene run that fails on the network is tried once more; one that still fails, or where the agent never started the long answer, is left out of n and counted. The scorecard says the date, model id, machine, how many sessions and minutes of Gemini Live it used. Recordings (left: the microphone, right: what the page played) and their event marks go to `bench/recordings/`; `tools/bench_video.py` cuts the 60-second off/on comparison video from them, so the video shows the same events the numbers count.

## Live tuning protocol (first thing to do with keys)

Run each case at least five times, with headphones, and rate "does this feel human?" from 1 to 5. Note the latency row for each.

| # | The user does | Expected |
|---|---|---|
| 1 | Tells a 10 s story without stopping | A quiet "mm-hmm" after 3 to 4 s; at most 3; never the same twice in a row |
| 2 | Says "well... so... I'm thinking" and goes quiet for 2 s | The agent waits and does not jump in |
| 3 | Interrupts the agent with the single word "stop" | The agent stops (needs `interrupt_min_words=1`, the default) |
| 4 | Says "mm-hmm" while the agent talks | The agent keeps talking. Expected to need `CADENCE_INTERRUPTION_MODE=adaptive`; in `vad` mode a spoken acknowledgement may stop the agent and `resume_false_interruption` then resumes it. Measure this first |
| 5 | Interrupts, and the earlier point still matters | New message answered first, then a one-sentence return to the earlier point |
| 6 | Talks for 35 s without stopping | The agent steps in politely and summarises |
| 7 | Asks something that needs the bot system | A filler only if the bot is slow, then the answer |
| 8 | The bot API is down | A short spoken apology, no crash |
| 9 | Asks a question while the agent's backchannel is playing | The clip stops; the answer starts promptly |
| 10 | Speaks very fast, then very slowly | Reply length and tempo follow |

Targets, to be confirmed on real calls: p95 first-audio latency at most 700 ms; no backchannel after a question; at most one backchannel per five seconds of user speech; the mean human rating at least 4 for cases 1 to 6.

## What to improve with the data

- Lexicons: add the words your callers really use to `negative_stems`, `positive_stems`, `acknowledgements`.
- Thresholds: `backchannel_min_speech_s`, `backchannel_cooldown_s`, `filler_latency_trigger_s` and the pace thresholds per locale.
- Phrases: remove the ones that sound off with your chosen TTS voice.
- If the numbers plateau, the next step is a learned model for end-of-turn and backchannel opportunity, trained on consented recordings (README roadmap).
