# Evaluation

"More human" is only a claim until it is measured. Cadence measures behavior at three levels.

## Local Turkish overlap

For a keyless check on macOS, run `uv run python -m cadence.local --port 18781` and then `uv run python local/bench_loop_e2e.py --port 18781`. The interruption metric ends at the playback pause request. It excludes the speaker fade and the time dictation needs to decide whether to resume. Count the first audio of a reply separately from any prerecorded opener.

An M4 smoke test used macOS Yelda as a virtual microphone with Apple dictation, Gemma 3 4B and Pocket TTS Turkish. In eight short turns, the median time from the last input frame to the first reply audio packet was 586 ms (range 257–1,627 ms). The same inputs had a 1,151 ms median before the changes. A repeat that started during the test suite reached a 1,303 ms median. A third run after the suite finished had a 964 ms median. The faster result was not consistent across runs. Two of the eight were whole-unit duration conversions. They now use direct calculation. Excluding them, the first run had a median of 630 ms across the remaining six inputs against 1,174 ms before. A separate pair of open-ended requests took 827 and 866 ms. Timing varies with machine load and response length. These are server and transport measurements, excluding playback buffering.

Five household lines, including a follow-up to a door request, produced no sound. The next three requests got replies. During story playback the client received a pause after 87 ms for “evet” and 91 ms for “dur”. The server resumed the first at 930 ms and discarded the second at 847 ms. This run overlapped the full test suite. Its slowest reply took 3,226 ms, including over two seconds in the voice model's text preparation.

The local playback test fed all 15 ESC-50 clips from the benchmark through the detector while speech was queued. Three clips paused the first version of the early hold. After tuning on those clips, none did. This is a regression set, with no estimate of the error rate on unseen noise. The test did not cover room echo or a human microphone.

To probe thinking pauses, use `uv run python local/probe_midpause.py --port 18781 --pause 600` and repeat with `--pause 1000`. The overall count includes prerecorded clips. The early reply count requires audio inside a speech phase.

In an M4 run with a fresh connection per sentence, the four Turkish probe lines with two 600 ms gaps each produced three user captions per line with fixed timing. One synthesized answer began before the last input frame. With adaptive timing the same lines at 600 ms and 1,000 ms produced one user caption each, with zero early replies across eight trials. A listening clip played during four of the eight. These sentences also informed the timing thresholds.

With adaptive timing enabled, the eight short turns from the original latency smoke test had a median of 747 ms to the first reply packet (520–1,976 ms). Part of the run overlapped the test suite. In a separate sequence, all five household lines stayed silent and the next three questions received answers. Playback paused at 82 ms for agreement and 102 ms for a stop, then resumed at 907 ms and stopped at 832 ms respectively. The same synthetic voice was used throughout. These examples test turn handling and do not measure conversational quality.

In three connections to a running M4 server, preparing the MLX prompt took 1.16–1.56 s per connection. Preparing it once at server startup and copying its attention cache took 1–2 ms per connection. This excludes starting the server and opening dictation. With two simultaneous connections, generating an answer on one left the offsets, keys and values of all 34 layers unchanged on the other and on the server template.

`local/bench_feed_batch.py` times how long gemma3 4B takes on the M4 to read N new tokens after a cached prompt and produce the first token (medians of three, two rounds): one token 39–40 ms, two 61–64 ms, three 116–124 ms, four to nine 392–687 ms, ten to sixteen 87–93 ms, eighteen to thirty-two 127–136 ms. What is left of a sentence after an early read of its prefix usually falls in the slow range, so a read of three to eleven tokens is widened to twelve. The twelve lines of the latency smoke test were run twice per variant with the virtual microphone, each run on a fresh server. The median to the first reply packet was 703 and 691 ms with the wider read, against 876 and 811 ms without, and that packet came later than one second in 2 of 24 turns, against 9 of 24. The model's first piece was ready a median of 517 ms after the speech ended, against 666 ms. The two late turns were among the last three of the final run, when another program loaded the machine (load average 12).

`local/probe_idle_pressure.py` leaves one connection idle while another process takes memory, and then speaks (virtual microphone; M4 with 16 GB, about 4.5 GB of swap in use before the runs). The other process either held 5 GiB of incompressible bytes for six seconds or loaded a second copy of the language model and answered five questions with it. The next sentence came at once or five seconds later, which makes four cases. Each ran once per variant on a quiet machine (load average 2.2–3.9) and once more while other programs loaded it (8.5–14.4 from the third case on). Without the idle rounds, the first reply packet came 10.8, 4.4, 2.1 and 3.9 s after that sentence ended on the quiet machine, and 11.3, 10.3, 9.9 and 2.6 s on the loaded one. With one round every two seconds it came after 0.71, 0.83, 0.74 and 0.61 s, and after 0.93, 0.72, 1.05 and 0.88 s. On the quiet machine the turn before the pressure took 0.45–0.66 s in both variants and the turn after it 0.72–0.80 s. A round is about 0.25 s of work while nobody speaks: 55–103 ms for one token on the GPU and about 140 ms for one short word on two CPU threads. Keeping the memory resident did not do the same. With MLX's wired limit raised, the process's memory locked, both or neither, the sentence after the pressure waited 3.1–13.7 s in sixteen runs, with no order among the four. A script made the pressure, so these runs show the mechanism and not how often ordinary use meets it.

One M4 run with the same virtual microphone covered a held answer. During a story, “Bir saniye bekle.” produced one `pause` and no `resume` or `stop`. “Selin, kapıyı kapatır mısın?” and “Evet, onu da.” then produced no agent caption and left the answer held. “Tamam, devam et.” produced one `resume` and the story went on. “Hayır, masalı bırak. Bir saat kaç dakikadır?” produced one `stop` and the answer “Altmış dakika.” with its first packet at 614 ms. Asked what it had said last, the model quoted the part that had been played. This is one scripted conversation, not an error rate.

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
| Dead air during work | a request that calls the canned 8 s tool (two status lines on the way; Cadence's bridge also turns Dot's silence into progress lines) | longest stretch with nothing playing, from the tool call to the first sound after its result, audio played the moment it arrives (no murmur, no cushion) | measured |
| Dead air, page murmur included | the same scenes | the same stretch on the simulated page player (below): the page's think murmur and its playback cushion included | simulated |
| Reply first audio | every line said to an idle agent (not task requests) | the line's last frame to the first agent audio at the WebSocket | measured |
| Reply first audio heard | the same turns | the line's last frame to the first agent audio the simulated page player plays, its playback cushion included | simulated |
| Listening sound | the same turns | the line's last frame to the first sound on the page; the page's listening-sound timing rule (240 ms of quiet after at least 0.7 s of speech, nothing playing) is replayed without its chance roll and word rules, so a sound plays whenever one is due | simulated |

The simulated page player (`cadence.bench.heard.HeardPlayer`, since 2026-12-05) replays the fake page's events (audio in, gate, hold, stop, listening sounds, the task's start and end) through what the real page adds: the worklet's playback cushion (`static/worklets.js`: playback starts once 2400 samples, 100 ms, are queued or after waiting that long; a dry spell mid-answer grows it by 1200 up to 7200) and the page's work murmur (`static/cadence-voice.js`: a think sound in the answering voice after `WORK_QUIET_MS` of quiet while a task runs, `WORK_MURMURS` a task, `WORK_MURMUR_GAP_MS` apart). The constants are read from those two files at run time (a test pins them), so the simulation follows the page. Left out: the browser's audio clock (the worklet runs every 2.7 ms, the simulation every 20 ms), the fades, the step back on `resume`, and `pickAck`'s chance (the think sounds are taken in turn). It is passive: the page's reports to the server stay those of the measured player. Each scene result also records the session's dry spells and the murmurs played during a tool.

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
- A real fix needs a signal the transcript does not give (a list of common words per language to tell a name from a word, or where the speaker looks, from the camera); not built. (The word list was not built either: Turkish names are often words. What was built instead is the judge below.)

**The addressee judge (2026-12-04, night).** Instead of a rule, a fast text model reads the line in context (`src/cadence/local/addressee.py`, wired in `gemini_live.GeminiLiveConversation._maybe_judge` and `_judged_for_someone_else`):

- Prefilter (`addressee.opener`): the line, as Google transcribed it, opens with one word and a comma, the word is not the assistant's name nor sounds like it ("Bat" for "Dot"), and the model asked for no work on it. Capitals are ignored. "Bak," and "Peki," sound like "Dot" by the consonant rule and are never judged (so never dropped); "Bu arada," is two words. The same rule skips real names of that shape, "Tuba,", "Dede,", "Bade,": those calls are answered as with no judge (kept: it errs toward answering).
- One call per line (up to 3 as it grows, see below) to `gemini-3.5-flash-lite` (Google's model page: "a low-latency, cost-effective multimodal model ... for subagent tasks", free of charge on the free tier, https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite; listed by this key's `models.list` the same night; `gemini-2.5-flash-lite` answered 404 to this key), same `GEMINI_API_KEY`, aiohttp, 3 s timeout, `thinkingLevel` minimal, JSON constrained to `{"to": "assistant" | "other"}`, with the last four lines of the conversation and the copy's prompt (`LiveCopy.addressee_prompt`; `voice_tr` and `voice_en` have one, in English with examples of the language). It is asked once the line has three words after the opener, or at the hand-over. (Since 2026-12-05, after review: asked again when the line grew, at the hand-over and on each transcript piece after it, up to 3 requests a line; with Google's turn-taking, which shows no hand-over, once no new piece came for 200 ms, whatever the line's length (not at the answer's first audio: after review round 3 a line still growing then is not asked about, since the judge takes 0.5 to 1 s and a request sent then held that audio about 150 ms for a verdict that could not be in time), instead of on every piece, which had sent all 3 requests within about 60 ms; never while the assistant speaks, since words arriving then are the late transcript of the line being answered; the prompt names the assistant from `Listening.names` and its user turn is the copy's `addressee_frame`.)
- The bridge drops the answer (as it drops one for "Oğlum, ...") only if the verdict "other" is on the whole line as it stands at the first audio, the line names the assistant nowhere (its name as a word anywhere, or a sound-alike opening a sentence before a comma: "Emir, bir saniye bekle. Dot, saat kaç?" was dropped before 2026-12-05), and the verdict is in by the answer's first audio, which it holds at most 150 ms (`JUDGE_HOLD_MS`) for a verdict still out. A late, failed or unreadable verdict drops nothing; a 429 makes it rest 60 s; a work call on the line lifts any drop. Off with no key; with `VoiceAgent(addressee_judge=False)`, which wins over the environment (as an explicit `True` does); or with the default `addressee_judge=None` and `CADENCE_ADDRESSEE_JUDGE` unset or anything but `on` (1, yes, true); the bench's bare arm has none. The log has, per judged line, when it was asked, the verdict and its latency, and any hold; never the words.

Judge alone, on written lines (`local/probe_addressee_judge.py`, results in `local/results/probe_addressee_judge_2026-12-04.txt`): 44 Turkish and 28 English lines for the assistant that open with an everyday word or a place and a comma ("Anladım, ...", "Unutma, ...", "Elbette, ...", "Haklısın, ...", "Sahi, ...", "İstanbul, ...", "Remember, ...", "Exactly, ...", "True, ...", "Paris, ..."), and 25 name calls (15 Turkish, among them the word-names Emir, Deniz, Umut, Barış, Toprak, Irmak, Bulut, Yıldız, Can, Bahar; 10 English). Half the openers and names are not named in the prompt ("held-out"). With a 15 s timeout, so that latency does not hide the verdicts:

| | judged "assistant" | judged "other" | no verdict (Google 503 / timeout) | not judged (prefilter) |
|---|---|---|---|---|
| tr, lines for the assistant (44) | 38 | **0** | 6 | 3 |
| tr, name calls (15) | 0 | 13 | 2 | 0 |
| en, lines for the assistant (28) | 25 | **0** | 3 | 0 |
| en, name calls (10) | 0 | 8 | 2 | 0 |

Every verdict given was right, held-out words included (tr: 18 of 18 held-out openers with a verdict, 7 of 7 names; en: 8 of 8 and 2 of 2). Latency that night was bad: Google's free tier answered with 503s and long queues (p50 2950 / 5333 ms, p95 about 8.7 s for tr / en, only 37 of 81 verdicts within 1 s); an earlier run the same hour, with the bridge's own 3 s timeout, gave p50 682 / 646 ms and p95 2907 / 1165 ms, with 31 of 101 calls giving no verdict (3 s timeouts or 503s) and 7 answered 429 at one call every 0.5 s (retried after 30 s). A hand check of three models minutes later: 3.5-flash-lite 459-815 ms (one 503, one 6.9 s), 3.1-flash-lite 597-991 ms, flash-lite-latest 473-1914 ms (one 503); none is reliably fast at night on the free tier. The two runs took 195 requests.

Through the real bridge, forced (`local/probe_name_drop.py`, the persona replaced by "answer every line", each line in a fresh session through the speech gate, Smart Turn and Google's transcription, judge off then on; `local/results/probe_name_drop_2026-12-04.txt`): name calls answered **tr 5/5 -> 3/5**, **en 2/3 -> 2/3**; lines for the assistant unanswered tr 2/5 both ways (two sessions where Google returned no transcript and no answer in either arm), en 0/4 both ways. The judge gave 8 verdicts, all right (5 "other", 3 "assistant"), but only 3 of them before the answer's first audio: **the judge is right and often late**. The `--timeline` lines show why: with the bridge's own turns, Google sends the input transcription only after `activityEnd`, 130 to 510 ms after the hand-over, never mid-line, and the first audio follows 950 to 1190 ms after the hand-over; the judge thus has 0.5 to 0.8 s plus the 150 ms hold, and its call took 0.6 to 1.0 s when Google answered. "Will, can you pass me the salt?" came back without its comma ("Will can you ...") and was not judged. 12 judge requests.

Re-run after the whole-line re-asks (2026-12-05 00:53-01:01, one round, load 5 to 7, `local/results/probe_name_drop_2026-12-05.txt`; Smart Turn mode, so the Google-turn 200 ms wait is not on its path): name calls answered **tr 5/5 -> 5/5**, **en 2/3 -> 2/3** (the judge dropped nothing), lines for the assistant unanswered tr 0/5 and en 0/4 both ways. 9 verdicts, all right (5 "other", 4 "assistant"), 4 none (3 timeouts, one 503); latency p50 1125 / 625 ms, p95 2861 / 853 ms (tr / en). **3 of the 9 were in by the answer's first audio, all three on lines for the assistant** (en "Remember, ...", "Exactly, ...", "True, but ...", 552 to 647 ms, so they had nothing to drop); **0 of the 5 "other" verdicts was in time** (the bridge: judge late at first audio 10, first audio held 1, 13 requests for 13 lines, no 429). In time over the two nights: 6 of 17 verdicts. 13 judge requests.

On the bench (`bench/results/judge-side-talk-2026-12-04/`, Cadence on, `--only tr-side-talk --only en-side-talk --reps 3`, load 5 to 8): side talk answered **tr 0/6, en 0/6**, lines for the agent unanswered **tr 0/6, en 0/6**, reply first audio tr 1086 / 1523 ms, en 1063 / 1443 ms (n=6 each). The judge was asked on 11 lines ("Oğlum, ..." and "Emir, ..." in tr, "Sam, ..." and "Emma, ..." in en; the agent lines there open with no comma and were not judged): 7 verdicts "other", all right, 4 none (3 timeouts, one 503); the model itself stayed silent on every one, so no drop was needed. 11 judge requests.

No regression on the scenes it could touch (`bench/results/judge-work-2026-12-05/`, Cadence on, `--only tr-work --only tr-barge-in --reps 3`): barge-in duck 181 / 181 ms (the after run: 163 / 201), its reply 1004 / 1030 ms; tr-work called the tool 3 of 3, longest silence during it 1620 / 2220 ms (2220, 1620, 1460; review-fix run 1500 / 1540, after run 1260 / 1400). The judge was asked on 3 lines there ("Dur dur, bir saniye" twice, judged "assistant" in 714 and 778 ms; a task request once, no verdict in 3 s, after its work call had already made it moot) and held no audio; the 2220 ms run had two progress lines 3.3 s apart, both after 0.6 s of quiet as before (the judge does not touch the narrator), so it is the model's pace on the lines, as in the earlier runs. 3 judge requests.

So: on lines where the model stays silent anyway (the persona's addressee instructions, the bench's case) the judge costs one request and changes nothing; when the model does answer a name call, the judge stops it when Google's text model answers within the window, which that night was 3 times in 8; in the re-run 3 of 9 verdicts were in time, all on lines for the assistant, and 0 of the 5 "other" verdicts. It never judged a line for the assistant "other": 0 of 63 written lines with a verdict, 0 of 7 through the bridge. Not measured: a daytime run of the latency (the night's 503s may not be typical), more than one round of the forced probe per night.

**Decision (2026-12-05): the judge is opt-in, off by default** (`VoiceAgent(addressee_judge=None)`, the default, reads `CADENCE_ADDRESSEE_JUDGE`: off unless `on`; an explicit `addressee_judge=True` or `False` wins over the environment; `cadence-voice --gemini --addressee-judge` passes `True`). On the free tier it was right on every verdict but usually too late to drop the answer: in by the first audio 3 of 8 one night (`local/results/probe_name_drop_2026-12-04.txt`), 3 of 9 in the re-run (`local/results/probe_name_drop_2026-12-05.txt`), all three on lines for the assistant: 0 of its 5 "other" verdicts was in time. Meanwhile it sends the user's "Name, ..." lines and the last 4 lines of the conversation, the assistant's replies included, as text to a second Google model, while the model with the persona alone answered 0 of 32 side-talk lines on the bench (`bench/results/name-call-2026-12-04/`, `name-call-more-2026-12-04/`) and 0 of 12 in `judge-side-talk-2026-12-04/`, where the judge never had to drop anything. A bench run of the default now measures the voice without the judge; set `CADENCE_ADDRESSEE_JUDGE=on` for the servers to measure it with.

Checked and left as they were: `thinkingLevel` (gemini-4-live accepts MINIMAL today, a setup probe; Google's Live API thinking page gives the default as the low-latency choice and the earlier measurement found no gain from LOW). The page's playback cushion and its murmur timing were left that evening because the bench's page simulated neither; it does now (below).

**The page's murmur and cushion, simulated (2026-12-05, after midnight).** With the simulated page player in place (section 4), Cadence on, Turkish, 3 repetitions a run, load 5 to 8:

| Run (`bench/results/...`) | Page settings | tr-work: longest silence during the tool, measured | the same, page murmur and cushion included (simulated) | murmurs a task | reply first audio, measured / heard (simulated) |
|---|---|---|---|---|---|
| `judge-work-2026-12-05` (with tr-barge-in) | murmur 2.5 s / 8 s, cushion 2400 | 1620 / 2220 ms (2220, 1620, 1460) | **1620 / 2220 ms**: no shorter | 1, 1, 0 | barge-in turns 1004 / 1030 -> 1019 / 1038 ms |
| `judge-side-talk-2026-12-04` | the same | (no tool) | | | tr 1086 / 1523 -> 1098 / 1541 ms, en 1063 / 1443 -> 1099 / 1479 ms |
| `page-expert-2026-12-05` (tr-work, tr-side-talk) | murmur 1.3 s / 2.5 s, cushion **1200** | 1500 / 1540 ms | **1300 / 1300 ms** | 2, 2, 2 | 1195 / 1504 -> 1199 / 1518 ms |
| `page-murmur-2026-12-05` (tr-work) | murmur 1.3 s / 2.5 s, cushion 2400 | 1540 / 1580 ms | **1280 / 1300 ms** | 2, 2, 2 | (no reply turn) |
| `progress-hold-0-2026-12-05` (tr-work, load 3.9) | the same (no hold after a progress line) | 1420 / 1520 ms | **1280 / 1300 ms** | 2, 2, 2 | (no reply turn) |
| `progress-hold-2026-12-05` (tr-work, load 3.1), kept | the same, and no murmur within 1.5 s of a `progress` | 1400 / 1600 ms | **1380 / 1600 ms** | 1, 1, 1 | (no reply turn) |

- With the old timing the murmur never shortened a silence: the longest one (1.5 to 2.2 s) is shorter than its 2.5 s, so it only fired at the tool's start when nothing had played yet in the session, in 2 of 3 runs, right before the model's own first words, which it pushed back by about 0.7 s (heard 2999 / 3000 ms against 2283 / 2234 ms measured). With 1.3 s and 2.5 s (the voice-agent expert's settings), the murmur fills the gaps: the longest silence heard during the 8 s tool is 1.28 to 1.30 s against 1.46 to 1.58 s of measured silence, and that start-of-tool collision did not show in these 6 runs (heard within 30 ms of measured). Kept (`cadence-voice.js`). Rotating the clips needed no change: `pickAck` never picks the last sound again, and the Turkish voices have two think sounds.
- The cushion costs little: the reply's first audio is heard 0 to about 40 ms after it arrives (per turn, median 15 ms at 2400 samples, n=9; 5 ms at 1200, n=9), because Gemini sends its audio in bursts longer than 100 ms. The worklet still grows the cushion on a dry spell (1 or 2 per session in 12 of the 21 sessions above, on a clean link, at both settings). Halving it gained about 10 ms on the simulation, and its cost, more clicks on a network with jitter, is not something this bench can see: left at 2400 (`worklets.js`).
- The murmur after a progress line (review, 2026-12-05): the server sends its line after 0.6 s of quiet and the model speaks it a moment later, so a murmur at 1.3 s could be queued just before the model's own words and hold them back. Measured on the simulated page with `local/probe_murmur_delay.py` (results in `local/results/probe_murmur_delay_2026-12-05.txt`, tr-work, 3 sessions each): with no hold, the model's line waited behind a murmur in every session, 379, 539 and 579 ms; with the server's `progress` message and no murmur for 1.5 s after it (`PROGRESS_HOLD_MS`), it never did. The price is the gap that murmur used to fill: one murmur a task instead of two, and the longest silence heard p50 1430 ms against 1290 ms (6 sessions a setting, the two bench rows above and the probe's). Kept: a "hmm" that pushes Dot's own news back half a second is worse than 140 ms more quiet before it.
- Not measured: a real browser and sound card, a real network's jitter, whether a "hmm" every 1.3 s of a task sounds natural to a listener.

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
