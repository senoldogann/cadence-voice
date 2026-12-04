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
