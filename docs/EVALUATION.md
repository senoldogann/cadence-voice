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
| Dead air during work | a request that calls the canned 8 s tool (two status lines on the way; Cadence's bridge also turns Dot's silence into progress lines) | longest stretch with nothing playing, from the tool call to the first sound after its result; the page's own think murmur is not simulated, so Cadence's figure is an upper bound | measured |
| Reply first audio | every line said to an idle agent (not task requests) | the line's last frame to the first agent audio at the WebSocket | measured |
| Listening sound | the same turns | the line's last frame to the first sound on the page; the page's listening-sound timing rule (240 ms of quiet after at least 0.7 s of speech, nothing playing) is replayed without its chance roll and word rules, so a sound plays whenever one is due | simulated |

Times are reported as p50 / p95 (nearest rank) with n, events as k of n. A scene run that fails on the network is tried once more; one that still fails, or where the agent never started the long answer, is left out of n and counted. The scorecard says the date, model id, machine, how many sessions and minutes of Gemini Live it used. Recordings (left: the microphone, right: what the page played) and their event marks go to `bench/recordings/`; `tools/bench_video.py` cuts the 60-second off/on comparison video from them, so the video shows the same events the numbers count.

### Results of 2026-12-04: baseline and after

Two full Turkish runs on the same day, machine and model (`gemini-4-live`, Apple M4, 3 repetitions, 72 sessions each): the baseline at `cd83405` (`bench/results/baseline-2026-12-04/`) and the run after the changes below, the code of `27eaab0` (`bench/results/after-2026-12-04/`). The table is in the README's Benchmark section. Each change was first measured on its own scenes, Cadence on only (`--arms on --only <scene> --reps 3`); those targeted runs are not committed, their numbers are here.

| Change | Where | Targeted run, Cadence on | Full run, Cadence on (baseline -> after) |
|---|---|---|---|
| Progress lines timed by the call's silence: one after 0.6 s with neither Dot nor the user talking (the request, then Dot's newest status), rotating no-news lines after 2.5, then 5, then 10 s; a line the model has not spoken gets one retry, then none until Dot is heard; 3 no-news lines a task at most, Dot's own statuses uncapped (after the reviews of 2026-12-04: the first version sent one every 2.5 s whether spoken or not, 24 in a 60 s task, and counted the user's talk as quiet; a cap of 4 lines in all then silenced Dot's statuses late in a long task; `tests/test_local_gemini_live.py` now counts 2 lines in 60 s unspoken, 4 spoken, and Dot's statuses at 30 and 45 s spoken after the cap) | `gemini_live._narrate_work`, `LiveCopy.work_waiting` | tr-work longest silence 1820 / 1760 ms (1.0 s of quiet), 1640 / 1480 / 2060 (0.8 s), 1400 / 2260 / 1420 (0.6 s, kept) | 3200 / 3220 -> 1260 / 1400 ms |
| Smart Turn judges each pause twice: P >= 0.95 ends the turn at 200 ms of quiet, else P >= 0.5 at 320 ms (the runs here used 0.9; raised to 0.95 after the review, so a comma's 0.91 never ends a turn early) | `turn_end.TurnTaker` | finished lines scored 0.95-0.99 at the early check; mid-sentence pauses 0.01-0.88, commas up to 0.91 (a comma's pause ended before 200 ms); in the full run 46 of 52 hand-overs came at 224 ms (the 32 ms windows) instead of 320 | reply p50 / p95 1052 / 1459 -> 999 / 1223 ms |
| An answer to half a sentence is held while the user goes on, and dropped up to its turnComplete or generationComplete if it began (or 6 s with none of its audio, or the whole sentence's work call); a work call it makes starts nothing (the model hears so, silently, and calls again for the whole sentence) | `gemini_live.feed_mic`, `_handle` | 0.6 s pause cut-ins 0/3 | 1/3 -> 0/3 (bare arm 0/3); 1.0 s: 1/3 -> 1/3 (bare 1/3) |
| A line surely for someone else gets no answer; a new turn closes the last line. After the review the server's rule is narrower (`Listening.addresses_other`: "oğlum", "kızım", "anne", "baba" and the like, not "abi", "abla" or "canım"; never a question; never a line the model asked for work on), since "Abi, yarın hava nasıl olacak?" and "Kızım, takvimime bakar mısın?" were silenced; the endearments and questions are the persona's call | `Listening.calls_someone_else`, `gemini_live._for_someone_else`, `_close_heard_line` | side talk 0/6 answered, but 2/6 lines for Dot dropped before the second fix (an ignored line got no turnComplete and its "Oğlum" was read into the next line); after it 0/6 and 0/6 | side talk 1/6 -> 1/6 ("Emir, gel bak, sen de makarna ister misin?", a call by name that the rule does not cover; the model answered it in 1 of 3); agent lines unanswered 0/6 -> 0/6 |
| The persona answers what it knows itself; the weather, news and prices always go to the tool | `locales/voice_tr.py` | yield scenes answered directly 3 of 3; tr-work called the tool 6 of 6 | the 4.5 s tail of the baseline (tr-yield-hihi rep 2: the model called `ask_dot` for "tell me Istanbul's history", said nothing until the first progress line) did not recur: yield replies 877-1081 ms |

Where a reply's time goes (the server log's per-turn lines, after run, 44 turns): hand-over at 224 ms of quiet in most turns, Google's first message (the user's transcript) p50 246 ms after the hand-over, its first audio p50 761 ms (700 ms in the baseline log), the WebSocket handshake p50 138 ms (about two round trips). Cadence's own path is the quiet it waits for; the rest is Google's, so a reply p50 of 800 ms would need a hand-over at about 40 ms of quiet. Not reached: reply p50 <= 800 ms (999), side talk 0/6 (1/6).

**Re-measured after the review fixes** (progress lines, the narrower side-talk drop, the hold, P >= 0.95; `bench/results/review-fix-2026-12-04/`, Cadence on only, `--only tr-work --only tr-side-talk --reps 3`, same day and machine, load 7.0): longest silence during the 8 s tool **1500 / 1540 ms** (1540, 1280, 1500; the after run had 1260, 1260, 1400), side talk answered **1/6** (the "Emir, ..." line once, as before; "Oğlum, ayakkabılarını giy" 0 of 3), lines for the agent unanswered **0/6**, reply first audio 1106 / 1248 ms (n=6). The server log shows the narrator unchanged on this scene: every progress line went after 0.6 s of quiet (2 or 3 a task, no retry, no back-off, the cap not reached), so the 240 ms between the two runs is the model's own start on the lines, not the new rules; three repetitions cannot tell them apart. The other rows of the tables above predate the fixes and were not re-run (the 0.6 / 1.0 s mid-pause scenes, the yield and noise scenes, the early-end threshold's effect on reply latency).

**A call by name: tried and rejected (2026-12-04, evening).** The "Emir, ..." line above was answered once. A server rule that muted any line opening with a capitalised word and a comma (unless the word was in a hand-made list of openers, named the assistant, or the line asked for work) was built and measured, then dropped:

- What the transcription gives (`local/probe_transcript.py`): Gemini's input transcription keeps the capital and comma of a vocative (" Emir, gel bak, sen de makarna ister misin?"), but it capitalises every sentence start, wrote "Dot, bana ..." as "Bat, bana ...", "Dur dur" as "Durdur," and left "Dot," out entirely in 4 of 4 tries through the bridge. A capital letter therefore says nothing about a name.
- Forced with an answer-everything persona, the rule took name calls answered from tr 6/6 and en 4/4 to 0. But the review ran it on everyday lines meant for the assistant and it muted tr 19 of 28 ("Anladım, peki bunu nasıl yaparım?", "Unutma, yarın saat üçte toplantım var.", "İstanbul, yarın kaç derece?") and en 15 of 17 ("Remember, ...", "Exactly, and what about tomorrow?"). Silencing the user is worse than an occasional reply to side talk.
- With the persona's addressee instructions, the model itself stayed silent on every line for someone else (`bench/results/name-call-2026-12-04/` and `name-call-more-2026-12-04/`, Cadence on, 3 + 5 reps): side talk answered **tr 0/16, en 0/16**, lines for the agent unanswered **tr 0/16, en 0/16**. Those runs had the rule in place but it never fired (no "the line called someone else" in either server log), so they measure the model and persona of today's code. Next to the 1/6 runs earlier the same day, this is the model's variance: a rare reply to a name call remains possible.
- A real fix needs a signal the transcript does not give (a list of common words per language to tell a name from a word, or where the speaker looks, from the camera); not built.

Checked and left as they were: `thinkingLevel` (gemini-4-live accepts MINIMAL today, a setup probe; Google's Live API thinking page gives the default as the low-latency choice and the earlier measurement found no gain from LOW), the page's playback cushion and its murmur timing (the bench's page simulates neither, so a change there cannot be measured here).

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
