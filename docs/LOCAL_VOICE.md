# Local voice: talking with Dot like with a person

Direction set by the author on 2026-12-02. The LiveKit-based worker (`cadence.agent`) stays as an optional cloud path; the goal is a local, low-latency, Dot-brained voice session that needs no cloud key by default and keeps the pure Cadence core (events, actions, policy, coordinator, pace, locales, replay tests).

## Targets (this Mac: Apple M4, 10 cores, 17 GB; p50 and p95, load average recorded)

| # | Target | Meaning |
|---|---|---|
| 1 | first sound after the user stops: at most **300 ms** | a short "hı hı" or acknowledgement, not necessarily the answer |
| 2 | first audio of a real answer, p50 at most **700 ms** | from the last word of the user |
| 3 | silence after the user interrupts: at most **150 ms** | the agent stops and remembers where it was |

"100x" is not a number; these are.

## Baseline today (LiveKit path, measured 2026-12-02, synthetic caller `tools/e2e_call.py`)

Conditions: Apple M4, load average 4 to 8 during the runs (it was 13 to 37 earlier in the day, those runs are not used here), LiveKit Cloud Frankfurt, STT Deepgram nova-3, LLM `inference:openai/gpt-4.1-mini`, TTS `inference:cartesia/sonic-3`. Small samples (n = 4 to 5 per kind): no p95 yet.

| What | Measured | Target |
|---|---|---|
| user stops → first sound, plain chat turn | median 1348 ms (best 1214, worst 2326 on a cold first turn) | 300 ms for a short sound, 700 ms for an answer |
| same with 0.25 s VAD silence (default now) | median 1233 ms (n = 3 clean turns) | |
| same, bot-tool turn | median 1326 to 1432 ms | |
| "hmm" opener from memory (new) | first sound about 1010 ms after the user stopped (opener clip 170 ms, then the answer at 2237 ms on a slow tool turn) | 300 ms |
| stage medians inside the agent | end of turn 431 to 597 ms, LLM first token 368 to 405 ms, TTS first byte 140 to 150 ms | |
| speech-to-text final after the last word, cloud | 320 ms (LiveKit Inference nova-3), 400 to 510 ms (direct Deepgram plugin), 450 ms (Cartesia Ink), 870 ms (xAI), 1190 ms (Speechmatics), 1570 ms (Gemini Live transcribe); in all of them the last words arrive only with the final | |
| user interrupts → agent silent | 2984 ms with LiveKit's 3 s echo warm-up, 706 to 1748 ms with 1 s (n = 3, high variance) | 150 ms |

What the baseline says: the cloud chain cannot reach the targets. Its floor is about 330 ms (final transcript) + 370 ms (first token) + 140 ms (first audio) + transport, around 1 s, and the interruption path goes through the cloud STT. The local components in Dot's own measurements are an order of magnitude faster (Apple on-device streaming Turkish STT: 22 ms from the endpoint to the final text when prepared, `AVSpeechSynthesizer` first audio 15 to 40 ms warm: `roadmap/1968.md`, `roadmap/voice-mode-design.md` in the Dot repository), which is why the direction is local first.

## What already existed in Dot

Dot (the assistant this voice was first built for) already had local streaming Turkish dictation on the Mac and an SVG character; neither is part of this repository.

## Transport: measured and chosen (2026-12-02, `local/bench_transport.py`, `local/device_latency.swift`)

| Candidate | Measured | Notes |
|---|---|---|
| WebSocket, binary 20 ms PCM frames, Python client | round trip median 0.24 ms, p95 0.45, worst 1.34 (n = 400, load 5.1) | |
| WebSocket from Dot's Chrome (page served by the local server) | round trip median 0.50 ms, p95 1.00, worst 4.00 (n = 400; timer resolution 0.1 ms) | `AudioWorklet` works; `AudioContext` base latency 5.3 ms |
| LiveKit server (Docker `--dev`) WebRTC audio track, two participants | one way median 54.8 ms, p95 58.5 (n = 12, load 6.9) | Opus 20 ms frames plus jitter buffer; Docker Desktop NAT makes it slightly pessimistic, a native server was not measured |
| Audio hardware, built-in MacBook Air devices (CoreAudio, buffer 512 frames) | input 11.7 ms, output 12.9 ms | the same for any transport |

**Decision: a plain WebSocket carrying PCM between the page and a local Python server.** It adds under 1 ms where WebRTC adds about 55 ms each way, which is a third of the 150 ms interruption budget and a fifth of the 300 ms first-sound budget. The page keeps `getUserMedia` echo cancellation, noise suppression and the web camera, and it is where Dot's character already lives. Risk to check with a real microphone and speakers: echo cancellation quality of the browser (Chrome) and of Dot.app's WebKit view; headphones remove the problem. A native `AVAudioEngine` voice-processing helper is the fallback if the browser's echo cancellation is not good enough.

## Interruption path, measured with a virtual microphone (2026-12-02)

`src/cadence/local` is the new local server (`python -m cadence.local`): a page with an AudioWorklet microphone and speaker, one WebSocket (`protocol.py`), a Silero speech detector (`vad.py`, the ONNX model already installed with `livekit-plugins-silero`, no cloud), and a `Session` that stops its speech the moment the detector hears the user. `local/bench_barge_in.py` plays the page's part: it streams a Turkish `say` voice as the microphone in real time while the server "speaks" a tone, and times the first speech sample against the `stop` message.

| Measured | Result | Target |
|---|---|---|
| first speech sample → `stop` message from the server | median 63 ms, p95 104, worst 104 (n = 20, missed 0, load 5.6) | 150 ms |

What is not in that number: the page empties its playback queue within one render quantum (about 3 ms) and the built-in speaker adds about 13 ms (CoreAudio). What it does not say: the virtual microphone has no echo, no noise and one clean voice; the speech detector decides after 64 ms of speech, so a real microphone with the agent's own voice leaking in may trigger false interruptions or need a longer decision time. Real microphone and speakers: **not tried yet**.

## The local loop (7b), measured 2026-12-03 with a virtual microphone

One command, everything on this Mac, no key: `make voice` (opens the page; the first start downloads gemma3 4B for MLX, 3.4 GB, and loads the voice, about a minute; Ollama is no longer needed, `--front ollama` keeps it as a fallback). Without `make`: `uv run --extra local python -m cadence.local --open`.

```
microphone -> Silero detector -> Apple dictation (cycle mode) -> Cadence core -> brain -> Pocket TTS -> speaker
                                      \-> opener / backchannel clips (pre-rendered, played from memory)
brain = routing.needs_dot(text) ? "Hemen bakıyorum." then Dot (own chat, own tools) : gemma3 4B on MLX (local, whole conversation kept in its KV cache)
```

| Part | File | What it does |
|---|---|---|
| loop | `conversation.py` | feeds the core with events, plays its actions, times everything; speculation, hold after a backchannel, take-back of a reply when the user goes on |
| speech | `session.py` | one playback queue (clips and speech), stop in the same event-loop turn, which words were heard |
| mouth | `pocket.py`, `clips.py` | Pocket TTS Turkish streaming; 17 short sounds rendered at start |
| brains | `mlx_brain.py`, `brains.py`, `routing.py`, `sentences.py` | gemma3 4B in front (MLX, persistent KV cache), Dot behind it, a plain rule decides which; text cut at the first comma |

How the core is used: `UserSpeechStarted/Ended`, `UserTranscript` (at each pause of a long turn: a "hı hı"?), `UserTurnCommitted` (opener, resume note, pace hint), `AgentSpeechInterrupted` (what was heard, so the next reply can go back to it), `ReplyLatencyMeasured`. Judgment stays in the core; the loop only times and plays.

**Measured** (`local/bench_loop_e2e.py`: a macOS `say` voice speaks 8 Turkish sentences x 4 rounds into the WebSocket in real time; Apple M4, load average 1.7 to 4.1, real Silero, real Apple dictation, real gemma3 4B on MLX, real Pocket TTS; "end of speech" is the last loud sample, so the detector's 192 ms is inside every number):

| Target | Result | Verdict |
|---|---|---|
| first sound after the user stops, at most 300 ms | `--brain routed`, 32 turns: 30 had an opener, p50 **222 ms**, p95 247, max 283; one turn without an opener was the max (542 ms) | met |
| first audio of the real answer, p50 at most 700 ms | p50 **589 ms**, p95 **884**, max 1228 (client side, n = 31). A run before the tail fixes: p50 674, p95 1078. Server timeline of the last run over 44 turns: p50 613, p90 1176, p95 1239 (it includes the barge-in rounds, whose replies carry a "you were interrupted" note) | **met** at the median; the p95 is better but the load average of this Mac jumped from 3 to 19 during the run (something other than this loop), so the tail is not a clean number |
| silence after the user interrupts, at most 150 ms | stop message p50 **64 ms**, p95 84, max 84 (n = 6) | met |

History of this number, same virtual microphone: Ollama gemma3:4b with a 61-word persona 1163 ms, with a 26-word persona and one exchange 736 to 858 ms, MLX with the conversation kept in its KV cache **631 ms**.

Where the answer's time goes now (server timeline, ms after the speech ended): turn decided 192, first piece of text about 250 to 450, first audio 70 ms later. The front model runs in this process on MLX (`mlx_brain.py`). Ollama re-read the whole prompt on every turn (gemma3's sliding-window attention defeats its prefix cache, 1.9 ms per prompt token); here the attention state of everything said so far stays in memory and a turn feeds only the new tokens (about 20). Measured by `local/probe_mlx_cache.py`: first token 140 ms whether the conversation is 100 or 470 tokens long. A consequence: the persona is read once, so it can be long and carefully written (it is about 330 tokens: a reaction word that fits the mood, then at most two short sentences).

Limit found the hard way: gemma3's sliding layers keep 1024 tokens; once the cache holds more, it wraps and cannot be cut back, which forced a full re-read (2.5 s) and made replies 3 to 6 s late after about ten turns. The conversation is therefore kept under 900 tokens and, when it outgrows that, cut to the newest 250 tokens in one go (a re-read of about 0.7 s once in a dozen turns: this is what the p95 still shows). The cut and the re-read now happen in the idle time after a reply (`_compact_when_idle`), so no turn pays for them.

Tail causes found in the timeline, and what was done: (1) a "hı hı" at the last pause of a sentence held the turn for 0.6 s (3 of 32 replies at 1.0 to 1.2 s): the hold is gone, the answer starts at once and the opener is skipped for a second after a "hı hı"; (2) the cache re-read, above; (3) what is left is the load of the machine and the 3 or 4 slow generations per run.

Also measured: Pocket TTS first chunk through the wrapper p50 37 ms (`local/bench_pocket_loop.py`); Ollama gemma3:4b first token p50 259 ms with a new question (67 ms when the whole prompt repeats); Apple dictation delivers the last words about 200 ms after the voice, its final about 36 ms after `end_utterance`.

Behaviours, each with a test (`tests/test_local_conversation.py`, `test_local_brains.py`) and seen in the real loop:
- **opener** at the end of the turn, from a clip, before the answer exists (played on every turn of 2 words or more; the library default is every other turn);
- **"hı hı"** at a pause inside a long turn (seen: the third pause of a 6 s sentence, reason `clause_boundary`; the two earlier pauses were `too_early`, the last was `cooldown`); the answer is not held back (a user who goes on has the reply withdrawn) and no opener follows within a second of it;
- **speculation**: the reply starts when dictation's text is complete (about the time the detector calls the turn over); a different final text restarts it, a near-identical one does not; if the user goes on before anything was heard, the reply is withdrawn and its text kept;
- **barge-in**: the user speaking over an audible reply or clip stops it at once; the words that had been played go to the core, and the next reply gets "you were saying ..." (`context note: resume`);
- **Dot**: a request for real work ("takvimden bakar mısın") is acknowledged at once and goes to Dot over its HTTP API in one chat for the whole session; its status line and result are spoken; leaving cancels the run. One real run was made (chat "Yarınki Toplantılar" in Dot).

**Not done, said plainly**
- **No real microphone yet.** The virtual microphone has no echo, no noise and one clean voice. The 192 ms turn end and the speaker-to-microphone leak of the agent's own voice are the two things most likely to need tuning in a room; use headphones for the first try.
- The detector ends a turn after 192 ms of silence. A person who pauses longer mid-sentence gets an opener and, if they go on, is not cut (the reply is withdrawn), but it can sound twitchy; `SpeechDetector(end_s=...)` in `server.default_detector`.
- The front model sees one exchange; Dot sees the whole chat but only the turns that were routed to it. Putting every voice turn into Dot's chat is 7c.
- The Dot chat runs with the chat's own settings (here: task mode, the main model, approvals as configured); a voice request can use tools. Nothing was changed in Dot.
- The front model (gemma3 4B) can be wrong and says so badly sometimes; the router sends anything about files, mail, calendar, web, reminders or code to Dot instead (16 of 16 test sentences routed right, `tests/test_local_brains.py`).

## Voice choice (author, 2026-12-03 evening)

After listening at home the author found **Cartesia "harika"**. It is a cloud voice, so it is an option, not the default: `make voice-cartesia` (`--tts cartesia`, `cloud_tts.py`, through LiveKit Inference with the project key in `.env`). Measured through the loop's wrapper: first audio 125 and 211 ms, 24 kHz. The text of every reply leaves the Mac and the free LiveKit plan has limited inference minutes. `make voice` stays offline with Pocket TTS. To get close to Cartesia without the cloud, the next step is the one in `research/local-voice/tts-natural.md`: a cloned real voice (the reference kit in `reference-reading.md`).

## First live try (author, 2026-12-03 17:40) and what it changed

The author talked to it with the Mac's own speakers. Verdict: the voice keeps cutting out, no flowing conversation, odd reactions. The virtual-microphone numbers had hidden all of it. Causes found and what was done:
- **Cut-offs.** (1) A turn ended after 0.2 s of silence, so a person who pauses mid-sentence was split in two and the first half was answered. Now 0.45 s, and the reply is prepared from the first 0.16 s of quiet but only spoken once the turn is over. (2) Any speech while the agent was audible stopped it at once, so its own voice leaking into the microphone could cut it. Now the speech has to last 150 ms (`barge_in_confirm_s`); shorter sounds never reach the conversation. (3) The page played each chunk the moment it arrived, so uneven arrival chopped the speech. The player now keeps a 150 ms cushion and counts dry spells (`playback ran dry` in the log). (4) The first piece of a reply is cut after at least three words, so there is no gap while the model writes the second.
- **Odd reactions.** The 4B local model answered the previous question, invented a day it never had and repeated "Şöyle ki" from its own instructions; the forced reaction word ("Of,", "Vay,") made it worse. The persona was rewritten (`persona.py`: no forced openers, no invented life, say so when the speech was not understood). The "evet" opener before an answer to "how are you?" is gone (openers are now hmm, şey, peki, and only every other turn).
- **A better talker.** Same eight spoken lines through three models (`local/bench_brain_quality.py`): gemma3 4B on MLX is fast (first piece about 480 ms) but talks badly; `openai/gpt-4.1-mini` and `google/gemini-3.5-flash-lite` through LiveKit Inference both talk like a person (first piece about 500 ms). `make voice-best` / `--cloud` uses the cloud model and the Cartesia voice. The words then leave this Mac; `make voice` stays fully offline with the small model.

Not verified: none of this has been heard by the author yet. With the cloud model the virtual-microphone run (load average 48, something else was loading the Mac) gave answers at about 0.85 to 1.0 s and barge-in at about 210 ms.

## Most human: Gemini Live speech to speech (2026-12-03 evening)

The author wanted a voice that talks like a person (hmm, şey, pauses, tone) and better than the outside examples, with no money to spend. A cascade cannot do the tone; a speech-to-speech model does it by itself.

- **Blind listen** (`local/tts/bench_human_lines.py`, local listening files (not published), key in `local/tts/results/human_lines_key.md`): six cloud voices on casual, disfluent lines. The author picked **Cartesia Leyla (C)** as the female voice and **Taylan (E)** as the male one: `make voice-best` / `make voice-best-male`.
- **Gemini Live** (`src/cadence/local/gemini_live.py`, `make voice-gemini`, `--gemini`): `gemini-4-live` is free of charge on the free tier (pricing page read 2026-12-03); the key is in a project without billing, so it cannot charge. Price of free: Google may use the conversations to improve its products, and the microphone audio leaves the Mac. Real work goes to Dot through a `NON_BLOCKING` `ask_dot` function: probed with a canned Dot answer, the model said "Hemen bakıyorum takvimine." at once and told the result in its own words when it came.
- **Measured** (virtual microphone, `local/bench_loop_e2e.py`, 8 turns and 3 barge-ins, load 3 to 6): default turn detection answered at p50 1017 ms and stopped at p50 311 ms. With high sensitivity and 300 ms silence: answer p50 955 ms (p95 1312), stop p50 236 ms (3 barge-ins). After the review fixes, rerun with 6 barge-ins (`local/results/gemini_live_e2e_2026-12-03.txt`, load 3.5): answer p50 918 ms (p95 1128), stop p50 263 ms (p95 448). A text-turn probe (`local/probe_gemini_live.py`) gives 490 to 680 ms to first audio, so most of the rest is the end-of-turn wait plus the network. Both are over the targets (700 / 150 ms); the cascade is faster, Gemini sounds human. A local barge-in detector was not added: with the speaker's echo it needs 150 ms of confirmation, about what Gemini already does.
- Listening files of three Gemini voices (default, Kore, Charon): local listening files (not published).
- **Faster and softer (2026-12-03 evening).** Where Gemini's ~0.95 s comes from, measured one server at a time (`local/bench_loop_e2e.py`, 8 turns each, load 2.5 to 6): end-of-turn silence 300 / 200 / 150 ms gave reply p50 961 / 1013 / 1035 ms, and 150 ms jumped in on 1 of 4 sentences with 450 ms mid-sentence pauses (`local/probe_midpause.py`; 0 of 4 at 200 and 300); thinking level default vs low gave 949 / 1035 vs 1104 / 1007 ms. So the wait is Google's, not ours: silence stays 300 ms and thinking stays default. What the page now does on its own side:
  - the jitter buffer starts playback after 60 ms (was 150), 90 ms off every reply;
  - listening sounds: when the user spoke for 0.7 s or more and has been quiet 240 ms while Dot is silent, the page plays a short "hmm" / "hı" recorded in the Gemini voice itself (`local/make_ack_clips.py`, `static/acks/`), once per turn, 80 % of turns; Gemini's answer queues behind it (simulated: the sound at 240 ms; none on a short "evet", while Dot talks, or once Gemini's audio arrived). Listening copies: local listening files (not published);
  - barge-in on the page: Dot starts yielding 60 to 80 ms after the user cuts in and trails off over 200 ms instead of a hard stop; a cough resumes after 0.9 s (simulated in node; not yet heard on the author's microphone).
  - persona rewritten: decides by itself what to do after a cut, answers questions about the conversation itself, says "bakıyorum" only while it really calls `ask_dot` (probed on Gemini: memory question answered with no tool call; calendar question called Dot and told the result).

Not verified: the author has not talked to it yet.

## Live try without headphones, and Turkish listening words (2026-12-03 night)

The author talked over the Mac's speakers and heard the voice "cut off with a tick" again and again.

- **Cause:** with high start sensitivity Gemini took Dot's own voice, leaking back into the microphone, for the user cutting in; and the 60 ms jitter buffer ran dry on network hiccups with a step to silence (a click).
- **Echo gate (`static/index.html`):** while Dot speaks and 300 ms after, each 20 ms microphone frame is compared with what the speakers played in the last 300 ms; the page learns the leak (`coupling`) and sends Google silence unless the microphone is 2.5 times above it for 80 ms. Then the gate opens with the onset frames, Dot ducks to a quarter, and Google's `stop` lets the sentence trail off. Simulated in node (leak 5 / 30 / 60 / 90 %, network jitter up to 120 ms plus a 250 ms stall): 0 false cuts in 5.5 s of Dot talking, the user's cut-in seen in 20 to 80 ms, 0 clicks.
- **Jitter buffer (`static/worklets.js`):** starts at 100 ms, grows 50 ms per mid-answer dry spell up to 300 ms; 5 ms fades at every start and dry spell. Dry spells and cut-ins are logged by the server.
- **Voice switch:** the page has a female (Kore) / male (Charon) / current voice picker; switching opens a new Gemini session in that voice (the conversation starts over). Checked in Chrome: the socket, the voice and its listening clips change, no console error.
- **Listening sounds by function** (sources: `docs/research/local-voice/turkish-backchannels-sources.md`; Spoken Turkish Corpus counts hıı 16.9 %, hı-hı 13.9 %, hı 13.6 %, haa 10.3 %, hmm 8.7 %): continuers (hı hı, hı, hıı, haa) after the user tells something, think sounds (hmm, hımm) after a question, detected from the last four words of the live transcript (mi/mı/mu/mü forms, ne/neden/nasıl...; 10/10 on test lines). Never the same sound twice in a row, never two within 4 s. Recorded per voice with a fresh session per sound and kept only when the clip's own transcript is the sound asked for (the model drifted within a session): Kore 9, Charon 10, default 10 clips.
- **Persona: tried, measured, reverted.** Seven rounds of a rewritten persona (each Turkish discourse marker for its job, limits per answer, the first word the topic itself, then set phrases: geçmiş olsun / başın sağ olsun / tüh / helal olsun) against the earlier one, on `local/eval_persona.py` (12 conversations plus 4 held out from the prompt's examples, x 2, interleaved on Gemini Live; the strong-judge verdicts of rounds 6 and 7 in `docs/research/local-voice/eval/`; the raw transcripts are not published). The counts moved the intended way (round 4: filler openings 58 % -> 11 %, markers repeated within an answer 14 % -> 0 %, markers in serious answers 9 -> 4; round 7: questions at the end 44 % -> 25 %). Naturalness did not: blind pairwise judges, order randomised, preferred the new replies in 9 of 32 (rounds 4 and 5, small model, both orders), 13 vs 17 (round 6, small model), 15 vs 17 (round 6, Opus) and 14 vs 18 (round 7, Opus). Fewer fillers read as colder and shorter, and longer prompts brought invented experiences ("my morning coffee") back. The persona stays as it was before; `eval_persona.py` stays for the next attempt. Not verified by ear: the author has not heard either side.

## Coughs, and no dead air while Dot works (2026-12-03 late)

The author: a cough or a crackle cut Dot off; and after "maillerimi kontrol et" Dot said one line and sat silent about 10 s.

- **Speech gate (`speech_gate.py`, Silero VAD already in the project):** Google hears silence until Silero is sure a person talks (while Dot speaks 5 of the last 6 windows of 32 ms at >= 0.9, while it is silent 4 of 5 at >= 0.85); then the last ~320 ms go first. The page only filters Dot's own leak and ducks on the server's `gate` message. Bench `local/bench_speech_gate_silero.py` (ESC-50: 10 coughs, 4 sneezes, 4 clicks, 4 keyboards, 4 knocks, 4 clock ticks; FLEURS Turkish female and male plus 10 natural voice clips; each loud and quiet, Dot speaking and silent): **4 wrong of 192** (all coughs: 1 of 20 while Dot speaks, 3 of 20 while silent; 0 of everything else), every speech play opened, median 200–220 ms after the voice began while Dot speaks, 160–180 ms while silent. A pitch-only check in the page was tried first and opened on 7 of 10 loud coughs; dropped. Live through the running server (`local/probe_gate_live.py`): two cough clips, no answer.
- **Dot's status while it works:** Dot's `narration` events carry `{tool, args}`, not text, and `first_words` text came 0.9 s in, so the bridge heard nothing. Now every line goes to Gemini as an intermediate tool response (`willContinue`, `WHEN_IDLE`, a real line, never an empty placeholder); since 2026-12-04 lines are timed by the call's silence, not the clock: after 0.6 s with neither Dot nor the user talking the model gets the request as its first line, then Dot's newest status (the newest wins), and with no news a rotating `work_waiting` line after 2.5, then 5, then 10 s of quiet. A line the model has not spoken gets one retry, then nothing until Dot is heard, and a task gets 3 no-news lines at most (`WORK_WAITING_LINES_MAX`); Dot's own statuses are never capped (the first cap of 4 lines in all, review round 2 of 2026-12-04, also silenced statuses at 30 and 45 s of a 60 s task). The first version of 2026-12-04 sent a line every 2.5 s whether spoken or not (24 in a 60 s task) and counted the user's own talk as quiet. Before: first at 1.5 s, one per 4.5 s, a placeholder at 3.5 s; cadence-bench tr-work's longest silence went from 3.2 s to 1.3 s (docs/EVALUATION.md). The no-news lines never say the task is nearly done: Cadence cannot know that. The page plays one "hmm" after 2.5 s of quiet while a task runs (two at most). A second `ask_dot` while one runs is answered silently; a `toolCallCancellation` stops Dot's run; `scheduling` is also at the response's top level (Voice Agent Expert's findings).
- **Dot's answer at `finish`:** the result was ready 8 s before `run_finished` (Dot's goal check). The bridge now takes it when the run calls `finish` and leaves the run to end on its own.
- **Measured, the same spoken mail question (Apple Yelda as the caller, real Dot run, real mail):** before, Dot's first sound 21.1 s after the question, Dot took 22.6 s; after the status fix, 4.8 s; after waiting lines and the early answer, **2.8 s to the first sound, two spoken updates, answer at 15.5 s, longest silence 8.1 s** (the page's "hmm" falls in it; the probe does not play it). Not tried by the author with a real microphone.

## Who ends the user's turn: Smart Turn v3 (2026-12-04, author's yes to the download)

- **Model:** `pipecat-ai/smart-turn-v3`, file `smart-turn-v3.2-cpu.onnx` (8.7 MB, sha256 `2bb02631…967e4f`, BSD-2-Clause) downloaded once into `~/.cache/cadence/` and checked against that sha256 (a source checkout's git-ignored `models/` is used first). It hears the end of the speech (intonation, last words) and says whether the turn is complete; its own benchmark gives 96.8 % on 966 Turkish samples. About 45 ms a call here (one timing run, under load); loads in ~0.1 s since 2026-12-04: the Whisper log-mel features are numpy (`whisper_features.py`, within 5e-6 of transformers'), no transformers import (it took ~3 s).
- **How (`turn_end.py`, `gemini_live.py`):** Google's detector is off (`automaticActivityDetection.disabled`). The speech gate's opening sends `activityStart` (which also cuts Dot off); at 136 ms of quiet the last 8 s are judged, P >= 0.95 → `activityEnd` at 200 ms (since 2026-12-04; 0.9 in the first version, but commas reached 0.91); else at 256 ms again, complete (P >= 0.5) → `activityEnd` at 320 ms; not complete → the turn stays open and ends after 1.2 s of quiet if nothing follows. If the user goes on (the gate's own opening rule, so a leaked "hı hı" does not count) within 2 s of a hand-over, a new turn opens from the voice's first window (the windows since the hand-over are held, ~220 ms) and Smart Turn keeps hearing the whole sentence. A Smart Turn error mid-call is logged and that turn ends on the silence rule. `CADENCE_GEMINI_TURN=google`, a missing model file, or a model that fails to load at start leave the turns to Google (logged).
- **What did not work:** ending at 160 ms of quiet. A comma's pause is ~200 ms and the first clause often sounds complete ("Türkiye'nin başkenti neresidir, …" P 0.89 at the comma), so the answer began before the sentence was over (the A/B's "answer" p50 188 / 173 ms after the end, `results/ab_turn_end_check160_2026-12-04.txt`); and Google does not drop an answer it has begun when a new `activityStart` follows. Hence 320 ms for an ordinary call, 200 ms only when Smart Turn is sure (P >= 0.95; commas scored up to 0.91). Since 2026-12-04 an answer to the first half that comes while the user goes on is held and dropped up to its turnComplete or generationComplete, or for 6 s at most (cadence-bench's 0.6 s mid-pause cut-ins 1/3 -> 0/3); Google's own `interrupted` during the hold mutes nothing past the hand-over, and a work call made on the first half starts nothing (the model gets a silent "not started" and calls again for the whole sentence).
- **Measured (`local/ab_turn_end.sh`, same `say` sentences, load 3 to 7; logs in `local/results/ab_turn_end_check320*`):** cut in on a mid-sentence pause (`local/probe_midpause.py --port`, 450 / 700 / 1000 ms pauses, 4 sentences each; these runs used the probe's own trim, it now plays cadence-bench's levelled lines) **7 of 48** with Smart Turn against **21 of 48** with Google's detector, over four runs each (at 1 s pauses 4 of 16 against 13 of 16). Answer's first sound: no clear change. Judging at 320 ms, Smart Turn's p50 was 983 / 1003 ms against Google's 921 / 929. Judging 64 ms earlier (now), it was 920 / 927 against 968 / 1036. Both are within the run-to-run spread. From the hand-over to Google's first audio p50 611 ms (server log, 56 turns, `results/smart_turn_handover_to_audio_2026-12-04.txt`): that is Google's own time, and even an instant hand-over gains only ~100 ms (`results/probe_manual_turn_2026-12-04.txt`), so the 700 ms answer target is not reachable on this path by turn-taking. In these runs neither the 1.2 s fallback nor the reopen fired (the logs count 0); both are covered by tests only. Not tried with a real microphone.

## Yielding without a seam (2026-12-04, author: "when it comes back after a cut, you hear the cut")

- **Why it was heard:** the gate's opening sent `activityStart` at once, and Google drops an answer for good when told the user spoke; its next answer starts afresh. So a "hı hı" or "evet" under Dot's voice killed the answer, and Dot came back with a new one ("desene baştan aldık konuyu", base run below). The page's 0.25 duck and 0.7 s resume only replayed what was already buffered, then the answer ended mid-sentence.
- **Now (`gemini_live.py`, `worklets.js`, `index.html`):** a voice under Dot's (Google still sending, or the page still playing, from the page's `busy` report) is not sent to Google. The page pauses Dot (60 ms fade, queue kept). Still talking 600 ms after the gate opened (or 2 s of on-and-off talk) is a turn: the page gets `stop` (120 ms fade, rest dropped), Google gets `activityStart`, a note of what was heard, and all the held audio from the first syllable. Quiet for 300 ms before that was a backchannel or a noise: the page gets `resume`, steps back to the last gap between words (the latest 10 ms window under a fifth of the peak, 100 ms to 0.8 s back) and fades in over 40 ms, so the talked-over word is said again whole. A single short word ("Dur.") counts as a backchannel; "dur bir saniye" is a turn. Within 2 s of a hand-over (`GOES_ON_S`) a voice is the user going on with the same sentence, so the turn reopens at once and Dot's early answer is dropped on the page (Google usually sends `interrupted`; if it finishes the answer instead, its rest is dropped up to turnComplete); in that window an "evet" under the first ~1.4 s of an answer also cuts it, as before. The page's own listening and work clips do not count as Dot speaking (a voice over one drops it). When Google ends the turns (no model, `CADENCE_GEMINI_TURN=google`) the server says so (`turns`) and the page resumes by itself after 0.7 s as before; otherwise its 2.5 s timer is only a safety net.
- **What was heard:** Gemini keeps everything it generated, though it streams ahead of the speaker. On a real cut the bridge sends a `clientContent` user note (turnComplete false) right after `activityStart`: the part of the answer whose audio had been played (audio sent minus the page's `queuedMs`, words placed by when their transcript arrived). Google accepts it mid-turn (`local/probe_heard_note.py`: no error, no close); asked "en son ne dedin?", 2 of 2 picked up at the heard point with the note, 0 of 2 without (one quoted a part never heard, one evaded).
- **Measured live through the server (`local/probe_yield_live.py`, 3 rounds each, `results/yield_live_2026-12-04.txt`):** "Evet." 3 s into an answer: **0 of 3 cuts** (paused at ~215 ms, resumed ~575 ms after the word began) against **3 of 3 cuts** on the base. "Dur bir saniye, aslında Ankara'yı soracaktım.": Dot quiet at 270–370 ms on both; answer about Ankara 0.88 / 1.04 / 1.10 s after the user ended against 0.99 / 1.10 / 0.99 s on the base (no change; Google learns of the cut ~400 ms later, but the held audio catches it up). Worklet in Node (`tests/test_local_player.py`): silent while paused, nothing lost, resume starts in the gap before the cut word, largest sample step 0.014 (no click; a hard cut steps ~0.3). Virtual microphone, no room, not tried by the author.

## Talk that is not for Dot (2026-12-04, author: "I talk to someone else in the room and it butts into everything")

- **Why it answered:** Gemini 4 Live may stay silent on its own (proactive audio, always on for this model, cannot be turned off; https://ai.google.dev/gemini-api/docs/live-api/capabilities, read 2026-12-04), but nothing told it the room has other people, so every turn got an answer ("Emrin olur! Sanal diş macunumu sürüyorum hemen").
- **Now:** the persona (`locales/voice_tr.py`, "Odada başkaları da var") has Dot weigh each line: a call to someone else by name or "oğlum/kızım/canım", orders and questions for a child, room chores it cannot do, a phone call: say nothing, not even "hı hı". "Dot", a request it can do, or the topic it was just talking about: answer. When in doubt and it was not in a conversation, keep quiet. The page's own listening sounds follow the same rule (`ackAllowed` in `index.html`): only within 15 s of Dot's last audio or when the line names Dot (naming Dot always wins), and never for a line that opens with a call standing alone ("Oğlum, ..."; "Canım sıkılıyor" is not one); tests in `tests/test_local_page_acks.py` (Node). A line Dot stays silent on is closed on Google's turnComplete, server and page alike, so the next line is judged on its own words.
- **Measured (`local/probe_addressee.py`, real Live sessions with the bridge's manual turns, `say` Yelda as the speaker, 5 scenes, 10 lines):** base persona: side talk answered **5 of 6**, lines for Dot unanswered 0 of 4. New persona, 2 rounds: side talk answered **1 of 12** (the first line of a fresh session, once), lines for Dot unanswered **0 of 8** (the unnamed "yarın için yapılacaklar listesi önerir misin?" too). Not yet tried in the author's room; the 15 s window and the vocative list are guesses to tune on his report.

## Status

| Step | State |
|---|---|
| baseline | written here |
| 7a transport | done: WebSocket PCM (numbers above), measured without a microphone |
| 7a STT and TTS candidates, local loop | STT measured (`research/local-voice/stt.md`); TTS: 99 listening files in local listening files (not published), table and path to under 300 ms in `research/local-voice/tts-natural.md`; waiting for the author to pick a voice by ear; author reference recording kit: `research/local-voice/reference-reading.md` |
| 7a voice choice | the author chose **Pocket-TTS Turkish** (2026-12-03). `src/cadence/local/pocket.py` is the mouth (streams, one thread, stops when interrupted), `python -m cadence.local` uses it by default (`--tts apple|tone`, `--voice female_1..3|male_1..3`); tested with a fake model only. **Not yet run with the real model**: it needs `pip install pocket-tts-turkish` (torch, about 1 GB) and waits for a quiet machine (load average above 8 at the time). Credit required: CC-BY-4.0 weights |
| 7b Cadence core on the local loop | built and measured with a virtual microphone (section above); all three targets met at the median (first sound 222 ms, answer 631 ms, stop 63 ms), the answer's tail is not (p95 1095 ms); **real microphone not tried**, author's turn: `make voice` |
| 7c Dot chat integration | not started |
| 7d character | not started |
| 7e camera | not started |
| 7f Dot's own voice | not started |
