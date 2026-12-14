# Cadence

**Human-like turn-taking for voice agents.** Cadence gives a voice bot the conversational habits that make people feel heard: a quiet "hı hı" / "mm-hmm" while you talk, a cough or a mouse click that does not cut it off, a pause to think that is not taken as the end of your turn, a soft hand-over when you cut in and a seamless resume when you only said "yes", short progress lines instead of dead air while real work runs, and staying out of talk that is not meant for it (you talking to your kid in the same room).

It ships with **Turkish** as the flagship language and **English**, and a language is one small file ([docs/ADDING_A_LANGUAGE.md](docs/ADDING_A_LANGUAGE.md)).

## Talk locally on an Apple silicon Mac

From this checkout, run `make voice` (Turkish) or `uv run --extra local python -m cadence.local --lang en --open` (English) on macOS with dictation and the Swift compiler available. The first run downloads gemma3 4B (3.4 GB), Pocket TTS and Smart Turn v3.2 (8.7 MB). Speech recognition, replies and speech synthesis run on the Mac without an API key.

The standalone page opens while the models load and switches to the voice controls automatically. It waits for readiness before offering microphone access. Later starts reuse short synthesized listening sounds and openers under `~/.cache/cadence/markers` (or `$XDG_CACHE_HOME/cadence/markers`). This cache contains no microphone audio, transcripts or replies.

In your own project it is one line:

```python
from cadence import VoiceAgent  # pip install "cadence-voice[local]"
from cadence.locales import voice_en  # or voice_tr, or a LiveCopy of your own

VoiceAgent.local(voice_en.COPY).run(port=8780)  # or .mount(your_aiohttp_app, "/voice")
```

The local engine can prepare an answer during a pause. It checks the final words and speaking pace before using it. If dictation retracts the words, the draft stays silent. The player skips introductory sounds when the draft is already complete or the clip would run past the expected reply. The English measurements use a virtual microphone.

Try pausing for a second in the middle of a sentence. Dot listens to the intonation before taking the turn. During an answer, try a short “evet”, then “dur”. The first lets the speaker continue and the second discards the queued answer. “Bir saniye bekle” holds the answer where it is: you can talk to someone else, and “tamam, devam et” picks it up from the same word, while a new request replaces it. After a clear request to someone in the room, short follow-ups such as “evet, onu da” can pass without a reply for up to eight seconds. Say “Dot” to address the assistant again. This uses the transcript and can miss ambiguous speech. See [the local evaluation](docs/EVALUATION.md#local-turkish-overlap).

## Try Gemini Live in 2 minutes

You need [uv](https://docs.astral.sh/uv/), a microphone, and a free Gemini API key ([aistudio.google.com/apikey](https://aistudio.google.com/apikey); a project without billing is enough).

```bash
uvx --from "cadence-voice[voice] @ git+https://github.com/senoldogann/cadence-voice" cadence-voice --gemini --open
```

It installs straight from GitHub (no PyPI release), asks for the key when `GEMINI_API_KEY` is not set (hidden, kept only in that process), and opens the voice page on <http://127.0.0.1:8780>. It talks only. Add `--demo-work` for a fake 6-second lookup tool, to hear the short progress line instead of silence and the hand-back of the result. The assistant is Dot, the Turkish persona; speak Turkish to it for the full effect. The microphone audio goes to Google, and on the free tier Google may use it to improve its products.

For hosted speech, choose a path below.

| | **Live path** (recommended) | **LiveKit worker** |
|---|---|---|
| Speech | Gemini Live speech-to-speech (a free-tier key works) | your STT, LLM and TTS through LiveKit Agents |
| Runs locally | Silero speech gate, Smart Turn v3 end-of-turn, listening sounds | the Cadence policy and coordinator |
| Needs | `GEMINI_API_KEY` | LiveKit plus speech provider keys |
| Start | `VoiceAgent(...).run()` and `cadence-voice.js` ([docs/INTEGRATION.md](docs/INTEGRATION.md)) | [Quick start](#quick-start-livekit-worker) |

Measured on the live path with a virtual microphone and a real Gemini Live session on an Apple M4 ([docs/LOCAL_VOICE.md](docs/LOCAL_VOICE.md) has each protocol): first reply audio about 0.6 s after the turn is handed to the model (about 0.9 s after you stop speaking); the voice ducks once the local speech gate is sure you talk, a median 200–220 ms after your first word while it speaks; 4 of 192 recorded noises (all coughs) let through as speech; side talk answered 1 of 12 times, against 5 of 6 without Cadence. Simulated in the page logic, not measured end to end: a listening sound 0.24 s after you stop. The author has talked to it through a microphone; those sessions are not a benchmark.

> On Gemini's free tier, Google may use the audio to improve its products, and the microphone audio leaves the machine. The addressee judge is **off by default**, so only the audio goes. Only when you turn it on (`CADENCE_ADDRESSEE_JUDGE=on`, `--addressee-judge` or `VoiceAgent(..., addressee_judge=True)`) do the transcript of each line that opens with one word and a comma ("Emir, ...") and the last 4 lines of the conversation, the assistant's own replies included (they can hold what your tool returned: mail, calendar entries), also go as text to a Google text model (`gemini-3.5-flash-lite`, same key and terms).

## Why this exists

A stock voice pipeline (VAD, STT, LLM, TTS) is sequential: the user stops, the bot waits, thinks, speaks. It never reacts while you talk, and its "interruption" is a hard cut-off. LiveKit Agents 1.9 already ships strong building blocks (semantic end-of-turn detection, adaptive interruption detection, preemptive generation). What it does not ship is the *behavior on top*: the turn detector predicts backchannel opportunities, but acting on them is still a `TODO` in the framework (`agent_activity.py`, `on_agent_backchannel_opportunity`). Cadence is that behavior layer, designed so that it can be measured and regression-tested instead of tuned by ear.

## What it does

| Behavior | How it works | Why it is not naive |
|---|---|---|
| **Backchannels** ("hı hı", "mm-hmm") | Played at clause boundaries while the user keeps the floor, from pre-rendered clips on a **separate audio track** | Never after a question (also when the question is split over two STT segments); empathetic for bad news, interested for good news, neutral when mixed; negation-aware ("kötü değil", "no problem", "sorunsuz" are not bad news); rate-limited per turn; never layered over the agent's own speech; never touches the chat history or the agent state machine |
| **Latency-aware fillers** ("let me see") | A filler is spoken only when the median of recent replies was slower than a trigger (0.8 s by default), and only for substantive turns | A filler used on every turn *adds* delay. The policy is fed the pipeline latency (LLM first token + TTS first byte + the end-of-turn delay), which a filler cannot inflate, so it switches itself off once the pipeline is fast again |
| **Bot-system fillers** | If a call to your bot system is still running after 0.6 s, the agent says a filler | Fast calls are never delayed by a pointless "one moment" |
| **Resuming after interruption** | When the user cuts the agent off, the next reply is told roughly what was said before the cut and to come back to it only if it still matters | Trivial fragments are dropped; the note applies to one reply only |
| **Taking the floor** | After 30 s or 110 words of monologue the agent steps in with a short phrase and a reply built from what the user actually said | Once per monologue; the user cannot talk over it and no tool runs, as in LiveKit's own default |
| **Pace mirroring** | Words per second of *actual speech* (pauses excluded) select a "short and quick" or "calm" style | Announced only when the class changes and applied to the agent's standing instructions, so the turn context stays untouched and preemptive generation keeps working; short turns are ignored; thresholds are per language |
| **Language packs** | Phrases, persona, every instruction and tool description the model sees, question and emotion lexicons per language | Turkish handled properly: dotted/dotless i, question particles that inflect, agglutinative stems, `-sız` negation |
| **Replay tests** | Every behavior above is pinned by a JSON conversation scenario that replays in milliseconds; real sessions can be recorded and replayed; a test fails when a decision reason has no scenario | No audio, no network, no keys needed in CI |
| **Latency budget** | Per-reply breakdown (end-of-turn, LLM first token, TTS first byte) from LiveKit's own metrics; `cadence-latency` exits 1 when p95 breaks the budget | "More human" becomes a number, not a feeling |

## Architecture

```mermaid
flowchart LR
    subgraph LiveKit["LiveKit Agents (adapter: cadence.agent)"]
      VAD[VAD / STT / turn detector] --> EV
      PLAY[Background audio track]
      SAY[session.say / turn context / instructions]
    end
    EV[events] --> CO[TurnCoordinator]
    CO --> AC[actions]
    AC -->|Backchannel| PLAY
    AC -->|Filler, Takeover| SAY
    AC -->|ContextNote: resume| SAY
    AC -->|PaceChanged| SAY
    CO --- PO[policy: pure decisions with reasons]
    PO --- LO[locales: tr, en]
    CO -.observer.-> REC[SessionRecorder JSONL]
    REC -.replay.-> SIM[cadence-eval]
```

The **core** (`events`, `actions`, `policy`, `pace`, `markers`, `locales`, `coordinator`) is pure Python: events in, actions out, no audio, no network, no clock. The **adapters** (`agent`, `backchannel_audio`, `backend`, `recorder`) connect it to LiveKit, to your TTS and to your bot. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Put the voice into your project

```python
from cadence import VoiceAgent  # pip install "cadence-voice[voice]"


from cadence.locales import voice_en  # voice_tr: Dot in Turkish


async def work(request: str) -> str:  # your app does the real work
    return await my_app.answer(request)


VoiceAgent(voice_en.COPY, work=work).run(port=8780)  # or .mount(your_aiohttp_app, "/voice")
```

In your page: `<script src="/voice/static/cadence-voice.js">` and `CadenceVoice({ onCaption, onState }).start()`. Persona, language and tool name are a `LiveCopy`. The whole guide, with a working example, is [docs/INTEGRATION.md](docs/INTEGRATION.md). This path is Gemini Live with Cadence's turn-taking around it and needs only `GEMINI_API_KEY`. The LiveKit worker below is the other way.

## Quick start (LiveKit worker)

You need [uv](https://docs.astral.sh/uv/), Python 3.11+ and **one** key: a [LiveKit Cloud](https://cloud.livekit.io) project (free plan). It connects the worker to your calls and, through LiveKit Inference, also supplies speech-to-text, a language model and text-to-speech. Other providers (Deepgram, Cartesia, Anthropic, OpenAI) are optional: each key you add becomes failover or a faster first choice, never a requirement. A profile that needs no cloud account at all is described in [docs/PROVIDERS.md](docs/PROVIDERS.md).

```bash
cp .env.example .env          # fill in the LiveKit URL, key and secret
make install                  # uv sync (every extra, for development)
uv run python -m cadence download-files   # VAD and turn-detector weights
make doctor LIVE=1            # which providers will run, and do they answer?
make dev                      # terminal 1: the agent worker
make web                      # terminal 2: demo page at http://127.0.0.1:8080
```

Without any keys you can already run everything that does not need a live call:

```bash
make check                    # ruff, mypy --strict, pytest (with coverage gate), scenario replay
```

### Connecting your bot system

Set `BOT_API_URL` (and optionally `BOT_API_TOKEN`). The agent gets one tool, `ask_bot`, which calls

```
POST $BOT_API_URL   {"request": "...", "session_id": "<room name>"}
200                 {"reply": "text to speak"}
```

with a connection pool, a timeout, one bounded retry on 5xx/timeouts, and a graceful spoken fallback when the bot is down. Without `BOT_API_URL` an echo backend answers and a warning is logged. To use MCP or an in-process call instead, implement the one-method `BotBackend` protocol in `cadence/backend.py`.

The Turkish persona addresses the user informally (*sen*). Change `_PERSONA` in `locales/tr.py` if your product needs *siz*.

## Configuration

Every field of `cadence.settings.Settings` can be set with an environment variable `CADENCE_<FIELD_NAME>`; unknown names are rejected so that typos do not pass silently. The ones you will touch first:

| Variable | Default | Meaning |
|---|---|---|
| `CADENCE_LANGUAGE` | `tr` | Locale: `tr` or `en` (also the STT/TTS language) |
| `CADENCE_PROFILE` | `cloud` | Default provider chains: `cloud` (your keys first, LiveKit Inference behind) or `local` |
| `CADENCE_STT` / `_LLM` / `_TTS` | the profile's | Provider chain, `vendor:model, vendor:model`; the first entry with credentials is primary, the rest failover ([docs/PROVIDERS.md](docs/PROVIDERS.md)) |
| `CADENCE_TTS_VOICE` | plugin default | Cartesia voice id; pick one that speaks your language well |
| `CADENCE_BACKCHANNEL_MIN_SPEECH_S` | `3.5` | User must have held the floor this long before the first backchannel |
| `CADENCE_BACKCHANNEL_COOLDOWN_S` | `5.0` | Minimum gap between two backchannels |
| `CADENCE_BACKCHANNEL_MAX_PER_TURN` | `3` | Cap per user turn |
| `CADENCE_BACKCHANNEL_MIN_CLAUSE_WORDS` | `4` | Shorter (accumulated) clauses get no backchannel |
| `CADENCE_FILLER_LATENCY_TRIGGER_S` | `0.8` | Fillers only when recent replies were slower than this |
| `CADENCE_TAKEOVER_AFTER_S` / `_WORDS` | `30` / `110` | When to take the floor |
| `CADENCE_INTERRUPTION_MODE` | `auto` | `adaptive` uses LiveKit's ML backchannel-vs-interruption detector |
| `CADENCE_INTERRUPT_MIN_WORDS` | `1` | With STT on, LiveKit ignores interruptions shorter than this: 1 lets "stop" stop the agent |
| `CADENCE_TURN_DETECTOR_VERSION` | `v1-mini` | Pinned so that `dev` and `start` behave the same; `v1` is LiveKit's hosted model |
| `CADENCE_LATENCY_BUDGET_MS` | `700` | Target: user stops speaking to first agent audio |
| `CADENCE_RECORD_EVENTS_PATH` | empty | Record events and actions as JSONL for replay (see Privacy) |

## Testing and evaluation

```bash
make eval                          # replay all conversation scenarios
uv run cadence-eval --replay recordings/session.jsonl --locale tr   # what would the policy do with a real session?
make latency                       # summarize metrics/latency.jsonl (exit 1 if p95 > budget)
```

Scenarios live in `scenarios/*.json` and are generated from `tools/generate_scenarios.py`. The full method, including the protocol for tuning on live calls, is in [docs/EVALUATION.md](docs/EVALUATION.md).

## Benchmark: does it feel human?

`cadence-bench` replays fixed situations through a real Gemini Live session, once with Cadence and once with the same model bare (Google's own turn detection, no speech gate, no listening sounds, no system instruction), and prints a scorecard. A virtual microphone plays the user: lines spoken by macOS voices (`say`: Yelda in Turkish, Samantha in English) and ESC-50 noises (downloaded on the first run and checked by sha256, never bundled; CC BY-NC). The scenes are fixed in a versioned manifest (`src/cadence/bench/scenes_v1.json`).

```bash
make bench-quick     # ~4 min: the Turkish quick scenes, once each, Cadence off and on
make bench           # every scene, Turkish and English, 3 repetitions (~40 min of sessions)
uv run cadence-bench --only tr-barge-in --reps 5
python3 tools/bench_video.py bench/recordings/<date>-<model>-quick   # the 60 s off/on video (ffmpeg)
```

`--arms off,on,local` adds the free on-device engine (`VoiceAgent.local`) on the same scenes; `--arms local` alone needs no key and no network. It takes no tool, so the work scenes are not played to it and its scorecard says "not measured" on those rows.

It needs macOS, a network and `GEMINI_API_KEY` (asked for when missing; not for a local-only run), and runs one session at a time. Results go to `bench/results/<date>-<model>[-quick].json` and `.md`; recordings (the microphone and what the page played, side by side) to `bench/recordings/` (not committed). How each number is taken is in [docs/EVALUATION.md](docs/EVALUATION.md#4-cadence-bench-live-scenes-cadence-on-and-off).

Two full Turkish runs of 2026-12-04 (`gemini-4-live`, Apple M4, 12 scenes x 3 repetitions x 2 arms, 72 sessions and about 19 minutes each): the **baseline** at commit `cd83405` ([bench/results/baseline-2026-12-04](bench/results/baseline-2026-12-04/2026-12-04-gemini-4-live.md)) and the run **after** the changes listed below it, at commit `27eaab0` ([bench/results/after-2026-12-04](bench/results/after-2026-12-04/2026-12-04-gemini-4-live.md)). Times are p50 / p95, counts k of n. Three repetitions are few: a count of 1 in 6 is one event, and the bare arm's own side-talk count went from 1/6 to 4/6 between the two runs with nothing changed in it.

| Metric | Off, baseline | On, baseline | Off, after | On, after | How |
|---|---|---|---|---|---|
| False cut-in on noises | 0/15 | 0/15 | 0/15 | 0/15 | measured |
| Noise paused the voice (a stutter, no cut) | n/a | 0/15 | n/a | 0/15 | measured |
| Cut in at a 0.6 s mid-sentence pause | 0/3 | 1/3 | 0/3 | 0/3 | measured |
| Cut in at a 1.0 s mid-sentence pause | 1/3 | 1/3 | 1/3 | 1/3 | measured |
| Barge-in: first word to the voice ducking | 238 / 430 ms | 184 / 202 ms | 255 / 361 ms | 163 / 201 ms | measured at the WebSocket |
| Goes on after a short "evet" / "hı hı" (higher is better) | 0/6 | 6/6 | 0/6 | 6/6 | measured |
| Side talk answered | 1/6 | 1/6 | 4/6 | 1/6 | measured |
| Lines for the agent left unanswered | 1/6 | 0/6 | 0/6 | 0/6 | measured |
| Longest silence during an 8 s tool | 8520 / 8680 ms | 3200 / 3220 ms | 8540 / 8580 ms | 1260 / 1400 ms | measured (page murmur not simulated) |
| User stops -> reply first audio | 1070 / 1328 ms (n=34) | 1052 / 1459 ms (n=34) | 1035 / 1345 ms (n=35) | 999 / 1223 ms (n=35) | measured |
| User stops -> first sound | 1080 / 1340 ms (n=34) | 240 / 1179 ms (n=34) | 1041 / 1358 ms (n=35) | 240 / 1180 ms (n=35) | simulated (page rule) |

What changed between the two (each measured on its own scenes first, [docs/EVALUATION.md](docs/EVALUATION.md#results-of-2026-12-04-baseline-and-after)): progress lines during a task timed by Dot's silence instead of the clock; Smart Turn ends a turn at 200 ms of quiet when it is sure (P >= 0.9 in these runs, 0.95 since); an answer to half a sentence is held while the user goes on; a line that calls someone else ("Oğlum, ...") gets no answer (since narrowed: "abi", "abla", "canım" and questions are left to the model), and a line Dot ignored no longer runs into the next; the persona answers what it knows without the tool. Since then (2026-12-04, night): a call by name ("Emir, gel bak, ...") is judged by a fast text model on the same key (`gemini-3.5-flash-lite`), which drops the answer when its verdict comes before the answer's first audio; it never judged a line for the assistant "someone else" (0 of 63 written lines with everyday openers such as "Anladım, ..." and "Remember, ..."), but on the free tier it was in time for 3 of 8 forced name calls ([docs/EVALUATION.md](docs/EVALUATION.md#4-cadence-bench-live-scenes-cadence-on-and-off)); bench side talk 0/6 in Turkish and in English, agent lines unanswered 0/6 and 0/6. The bench also simulates the page's playback cushion and work murmur now, in rows marked simulated. Reply latency barely moved: from the hand-over Google takes a p50 of 700 to 760 ms to its first audio, so a reply p50 under 800 ms is out of reach on this path by turn-taking alone. The earlier quick run (one repetition, a smoke test) is in [bench/results/2026-12-04-gemini-4-live-quick.md](bench/results/2026-12-04-gemini-4-live-quick.md).

## What is verified

Verified by automated tests in this repository (`make check`):

- the decision policy, the coordinator, the language packs (including negation and look-alike-word traps), pace tracking, settings validation, the bot bridge (retries, timeouts, malformed replies, cancellation, a failing callback), the clip cache and player, event recording and replay, latency maths;
- 44 replay scenarios in Turkish and English, and a test that fails when a decision reason (found in the syntax tree) has no scenario;
- the agent inside a **real** `AgentSession` in text mode with a scripted LLM: greeting, tool schema, tool execution, the takeover reply seeing the user's monologue and being sent without tools, live instruction updates for pace, and acceptance of our turn-handling options (`auto`, `vad`, `adaptive`);
- the event wiring with LiveKit's real event and message types;
- `ruff`, `ruff format`, and `mypy --strict` against LiveKit's real type information;
- `cadence-bench`'s manifest rules, scoring maths, sounds (with fake `say` and downloads), the bare baseline bridge, and every scene kind against a scripted local voice server; the demo's key prompt and fake lookup tool.

Verified on 2026-12-04 with a live Gemini Live key: the `cadence-bench --quick` run and the two full Turkish runs in the Benchmark section (both arms), and the one-line demo installed by `uvx` from a local clone of this commit: it asks for the key on a terminal, stops with a message without one, and serves the page and a Gemini session. Not yet verified: the same line against the GitHub URL before this commit is pushed, and the model actually calling `--demo-work`'s tool on a spoken request.

Verified on 2026-12-02 with live keys, by `tools/e2e_call.py` (a synthetic caller whose Turkish voice comes from the project's own TTS chain), `cadence-doctor --live` and `tools/measure_llm_ttft.py`, against a LiveKit Cloud project in Frankfurt and a worker on a MacBook (Apple M4). Only the LiveKit, Deepgram and Anthropic keys existed, so the five chain entries that had credentials were exercised and the two that had none (`cartesia:sonic-3`, `openai:gpt-4.1-mini`) were not:

- those five answered in Turkish: Deepgram nova-3 (direct) and LiveKit Inference's copy of it heard 89% and 100% of the words of a spoken probe phrase; Cartesia sonic-3 through LiveKit Inference spoke it with a first audio chunk after about 430 ms; Claude Haiku 5.5 (direct, Anthropic key) and GPT-4.1-mini (through LiveKit Inference) answered;
- over a real room the agent greets on join and answers a Turkish question with a non-empty Turkish reply (the checker only asserts non-empty; I read the transcribed text), and it stops speaking 0.8 s and 1.8 s after the caller starts talking over it (two runs, no recording kept);
- the 15 backchannel clips render through the live TTS ("backchannel clips ready: 15 of 15");
- provider failover is covered by tests with scripted providers (`tests/test_providers_failover.py`); it was not triggered against a real vendor outage.

**Not met, and not representative:** first audio came 2.4 s after the caller stopped on an ordinary turn and 5.4 s on a turn that used the bot tool (two LLM round trips), against a 700 ms target. The machine was running at a load average of 13 to 37 and LiveKit's Silero VAD warned that it ran slower than real time. An event-loop stall of 4.6 s (importing the Anthropic SDK inside the call) was found and moved to `prewarm`; that change is unit-tested but the latency effect was not re-measured separately. Re-measure on quiet hardware before drawing conclusions. The model is the part you choose: in `tools/measure_llm_ttft.py` runs GPT-4.1-mini and Gemini 2.5 Flash-Lite (both through LiveKit Inference) took roughly 400 to 500 ms to the first token, Claude Haiku 5.5 between 540 ms and 1.75 s depending on the run.

**Not verified yet** (needs a microphone): the feel and timing of backchannels with a human voice, echo behavior of the background track in browsers, whether LiveKit's `adaptive` interruption detection (a hosted inference service) works with your project setup, accuracy on noisy speech. These are the first things to measure; the protocol is in [docs/EVALUATION.md](docs/EVALUATION.md).

## Known limits

- STT engines emit final segments at every small pause. Cadence accumulates segments up to the end of the sentence, but the *first* piece of a question split in two ("bu akşam hava" | "nasıl olacak") can still earn a backchannel before the question word arrives. `backchannel_min_clause_words` softens this.
- Emotion detection is a word lexicon with directional negation windows, not a classifier. It errs toward the neutral sound, with two known exceptions on the unsafe side: English negations further than three tokens before the cue ("I'm not even a little bit tired") and "ne kadar güzel"-type exclamations built on a question phrase, which read as questions and merely suppress the backchannel.
- Cartesia returns no word timestamps for Turkish on `sonic` models, so "what was said before the cut" is LiveKit's estimate from the speaking rate; the prompt says "roughly" for that reason.
- A resume note is added to the turn context and therefore replaces the preemptive reply for that one turn (interruptions are rare, pace changes are not affected).
- A pace change is written into the agent's instructions while the turn is being completed, so it takes effect from the *next* reply, not the one being prepared.

## Roadmap (not built)

1. Collect consented Turkish dialogue recordings with the built-in recorder and use them to calibrate the lexicons and thresholds.
2. Fine-tune a Turkish end-of-turn and backchannel-opportunity model on that data.
3. Evaluate a full-duplex speech model behind the same event/action boundary (LiveKit Agents 1.9 already has a `DuplexModel` abstraction).

## Privacy

Session recording is **off by default**. A recording contains the user's transcripts; treat it like a call recording: get consent where the law requires it (GDPR, KVKK), restrict access, and set a retention period. Tell users they are talking to an AI.

The Gemini voice (`VoiceAgent`) sends the microphone audio to Google's Gemini Live; by default that is all that goes. Its addressee judge is **opt-in** (off by default): measured on the free tier it was right on every verdict but usually too late to drop the answer (in time 3 of 8 one night; in the re-run 3 of 9, all on lines for the assistant, and 0 of 5 "other" verdicts), and the model with the persona alone answered none of 32 side-talk lines on the bench ([docs/EVALUATION.md](docs/EVALUATION.md)). Only when you turn it on (`CADENCE_ADDRESSEE_JUDGE=on`, `cadence-voice --gemini --addressee-judge` or `VoiceAgent(..., addressee_judge=True)`; an explicit `addressee_judge=False` keeps it off whatever the environment says) does it send text to a second Google endpoint (`generateContent` on `gemini-3.5-flash-lite`, the same key and terms): the transcript of each line that opens with one word and a comma ("Emir, gel bak, ...") and the last 4 lines of the conversation, the assistant's spoken replies included, which can hold what your tool returned (mail, calendar entries, files). On the free tier Google may use both to improve its products.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
