# Changelog

## Unreleased

A benchmark for "feels human", and a demo in one command.

- `cadence-bench` (`make bench`, `make bench-quick`): fixed scenes (`src/cadence/bench/scenes_v1.json`, Turkish and English) replayed through a live Gemini Live session with Cadence on and with the same model bare; false cut-ins on ESC-50 noises, cut-ins at 0.6 / 1.0 s pauses, barge-in duck, resume after "evet", side talk, dead air during an 8 s tool, reply first audio and listening sound, each p50/p95 or k of n and marked measured or simulated. Writes `bench/results/<date>-<model>.json` and a Markdown scorecard with the sessions and minutes used. `tools/bench_video.py` makes the 60 s off/on video from its recordings.
- One-command demo: `uvx --from "cadence-voice[voice] @ git+https://github.com/senoldogann/cadence-voice" cadence-voice --gemini --open` asks for `GEMINI_API_KEY` when it is missing instead of failing; `--demo-work` adds a fake 6 s lookup (`LiveCopy.demo_status`, `demo_result`) to hear the progress lines and the hand-back.
- Measured with it (Turkish, 3 repetitions, baseline vs after, docs/EVALUATION.md): progress lines during a task are timed by Dot's silence (0.6 s of quiet; `LiveCopy.work_waiting` for lines with no news; `CADENCE_WORK_QUIET_S`), longest silence during the 8 s tool 3200 -> 1260 ms; Smart Turn ends a turn at 200 ms of quiet when P >= 0.9 (`CADENCE_TURN_EARLY_MS`); an answer to half a sentence is held while the user goes on (0.6 s mid-pause cut-ins 1/3 -> 0/3); a line calling someone else (`Listening.calls_someone_else`) gets no answer and an ignored line no longer runs into the next; the persona answers what it knows without `ask_dot`. Reply first audio p50 / p95 1052 / 1459 -> 999 / 1223 ms; side talk stayed 1/6.
- After review of those changes: progress lines no longer pile up (a line the model has not spoken gets one retry, then none until Dot is heard; no-news lines back off 2.5 -> 5 -> 10 s, 3 a task at most, while the host's own `on_status` lines are never capped, so news late in a long task is still spoken; none while the user talks; no "nearly there" line, Cadence cannot know that). Smart Turn's early end needs P >= 0.95 (commas reached 0.91). The server drops an answer only for a line surely for someone else (`Listening.addresses_other`: "oğlum", "kızım", "anne", "baba", ...; no question; never when the model asked for work on it): "Abi, yarın hava nasıl olacak?" and "Kızım, takvimime bakar mısın?" are answered again. A held half answer is also let go on its generationComplete, after 6 s with none of its audio, after Google's own `interrupted`, or when the whole sentence's work call comes, and a work call made on half a sentence starts nothing (`LiveCopy.work_too_soon`). A dropped answer's 6 s limit runs from its last audio, so a long answer for someone else never turns audible mid-sentence. `--gemini --test-controls` now enables the `say` control (it was ignored); `VoiceAgent.app(test_controls=True)`. Re-measured on tr-work and tr-side-talk (3 reps, Cadence on): longest silence during the 8 s tool 1500 / 1540 ms (the narrator's timing on that scene is unchanged; model variance), side talk 1/6, agent lines unanswered 0/6.
- `local/probe_midpause.py` and `local/probe_yield_live.py` now run the matching bench scenes; `local/bench_loop_e2e.render` uses the bench's cached lines.
- Addressee judge (2026-12-04): a line that opens with one word and a comma ("Emir, gel bak, sen de makarna ister misin?"; not the assistant's name, no work call) is shown with the last four lines to `gemini-3.5-flash-lite` on the same `GEMINI_API_KEY` (one call, JSON `assistant` / `other`, `src/cadence/local/addressee.py`); the bridge drops the model's answer only when "other" is in by the answer's first audio (held 150 ms at most). Late, failed or rate-limited: nothing dropped. Prompt per copy (`LiveCopy.addressee_prompt`, Turkish and English); off with no key, `CADENCE_ADDRESSEE_JUDGE=off` or `VoiceAgent(addressee_judge=False)`; `CADENCE_ADDRESSEE_MODEL` picks another model. Replaces the capital-and-comma rule tried and rejected the same evening. Measured (docs/EVALUATION.md): all 84 verdicts right on 97 written lines (0 of 63 lines for the assistant judged "other", held-out openers and word-names such as Emir, Deniz, Umut included); through the bridge with an answer-everything persona, name calls answered tr 5/5 -> 3/5, en 2/3 -> 2/3, because Google sends the transcript only after the hand-over and the judge's call (0.6 to 1.0 s, 3 s or a 503 that night) often comes after the first audio; bench side talk tr 0/6 and en 0/6, agent lines unanswered 0/6 and 0/6.
- Bench: the page's playback cushion and work murmur are simulated (`src/cadence/bench/heard.py`, constants read from `cadence-voice.js` and `worklets.js`), with two new rows marked simulated: "Longest silence during a tool, page murmur included" and "User stops -> reply first audio heard, cushion included". The measured rows and the scene manifest are unchanged.
- The page's work murmur comes after 1.3 s of quiet during a task, 2.5 s apart (was 2.5 s and 8 s): simulated on tr-work, the longest silence heard during the 8 s tool 1280 / 1300 ms against 1540 / 1580 ms measured; with the old timing it never shortened a silence and fired only at the tool's start, before the model's own first words. The playback cushion stays at 100 ms: halving it gained about 10 ms in the simulation.

One way in for other projects (docs/INTEGRATION.md).

- `cadence.VoiceAgent(copy, work=...)`: the Gemini Live voice with all of Cadence's turn-taking as one class, with `run()`, `mount(app, prefix)`, `app()`, `load()` and `conversation()`. A work handler is `async (request) -> str`, or `(request, on_status)` to report progress. `authorize(request)` for the host's own check.
- `LiveCopy` (`cadence.locales.live`): persona, language, tool name and description, every line the model sees and the client's listening words (`Listening`), validated when made. `voice_tr.COPY` (Dot, Turkish) and a neutral `voice_en.COPY`. The browser client holds no language any more.
- `static/cadence-voice.js`: the page's voice logic (echo filter, barge-in, listening sounds, work murmurs) as a UI-free client, `CadenceVoice({...}).start()`; the demo page is a thin user of it. Assets resolve next to the script, so the voice can be mounted under any prefix.
- Who may connect: a page of the server itself only under a loopback name (closes DNS rebinding), listed `allowed_origins` (with CORS on `/static`), an Origin-less client only from this machine.
- Light install: the core has no dependencies; extras `voice` (16 packages, 117 MB), `livekit`, `local`. Before, every install pulled LiveKit Agents and its plugins (96 packages, 484 MB).
- Silero VAD ships in the package and runs on onnxruntime directly (same probabilities as the LiveKit plugin). Smart Turn's features are numpy (load 3 s to 0.1 s, no transformers), and its model is fetched once into `~/.cache/cadence` against a pinned sha256.
- `cadence-voice` command (the same as `python -m cadence.local`). `GeminiLiveConversation` takes `copy`, `api_key` and `work` (was `ask_dot`); `PAGE_VOICES` is `DEFAULT_VOICES`. A cached Smart Turn that no longer matches its sha256 is fetched again.
- Breaking: `pip install cadence-voice` alone no longer installs LiveKit; use the `livekit` extra for the worker. A page served under a non-loopback name must now be in `allowed_origins`.

## 0.4.0

Provider independence: no single vendor, and no more than one key, is required.

- **Provider chains** (`cadence.providers`): speech-to-text, language model and text-to-speech are each an ordered chain of `vendor:model` entries (`CADENCE_STT`, `CADENCE_LLM`, `CADENCE_TTS`). An entry without credentials is skipped, so a chain can list every provider you might want and still run on one key; several usable entries run behind LiveKit's `FallbackAdapter`, with a log line when a provider drops out or comes back.
- Vendors: LiveKit Inference (one LiveKit key for all three kinds), Deepgram, Cartesia, OpenAI, Anthropic, Ollama and any OpenAI-compatible server on your own machine (`local`). Adding a vendor is one factory function and one registry line.
- Profiles: `cloud` (default) and `local` (nothing leaves the machine).
- `deploy/local/` and `make local-up`: an open-source LiveKit server and a Speaches server (faster-whisper and Piper) in Docker, plus Ollama for the model; `CADENCE_PROFILE=local` sends nothing to a vendor. A synthetic call through the Docker LiveKit server worked (one of two first attempts was not dispatched); the language model, Piper and Whisper small each answered correctly alone but the speech models are far too slow on a CPU-only Docker VM that shares a busy laptop (see docs/PROVIDERS.md).
- LiveKit Inference credentials: `LIVEKIT_INFERENCE_API_KEY` and `..._SECRET`, or the project's own key when `LIVEKIT_URL` is a `*.livekit.cloud` host. A self-hosted server's dev key is rejected by the inference gateway, so such entries are skipped instead of failing mid-call.
- `cadence-doctor` (`make doctor`, `LIVE=1` for real requests, `--timeout` for slow local models; probes run side by side and a model slower than LiveKit's 5 s limit counts as failed): shows which providers will run and which keys are missing, checks local servers, and probes every provider live, including a TTS-to-STT loopback in the configured language.
- Plugins are imported in `prewarm`, not during the first call: importing the Anthropic SDK inside a call held the event loop for 4.6 s.
- `tools/e2e_call.py`: a synthetic caller that joins a real LiveKit room and measures greeting, first-audio latency and barge-in. `tools/measure_llm_ttft.py`: time to first token of candidate models with the real persona.
- Breaking: `CADENCE_STT_MODEL`, `CADENCE_LLM_MODEL` and `CADENCE_TTS_MODEL` are replaced by the chains above; `cadence.agent.build_session` now returns the session and a `Pipeline`. `Locale` gained the required `probe_phrase` field.
- Tests run with a clean provider environment (a developer's `.env` no longer changes results).

## 0.3.0

First structured release of the project (earlier work was a single prototype script).

- Pure conversation core: events, actions, policy, coordinator, pace tracking, discourse markers.
- Language packs for Turkish and English; a language is one file.
- Backchannels from pre-rendered clips on a separate audio track; never after a question; empathy and interest variants.
- Latency-aware fillers; bot-system call fillers only when the call is actually slow.
- Resume-after-interruption note for the model; floor-taking once per monologue, with the user's words handed to the model and tools disabled.
- Pace mirroring measured on actual speech, announced only when the class changes and applied to the standing instructions.
- Filler policy fed with filler-independent pipeline latency, so it cannot lock itself on.
- Negation-aware (directional, clause-bounded), collision-safe emotion lexicons; Turkish question particles in every person and tense.
- Resilient HTTP bot bridge (connection pool, timeout, bounded retry, cancellation).
- Session recorder and replay simulator with 44 scenarios (`cadence-eval`) and a test that every decision reason is pinned by one.
- Latency breakdown from LiveKit metrics with a p95 gate (`cadence-latency`).
- Typed, validated settings with a typo guard for `CADENCE_*` variables.
- Apache-2.0 license.
- CI (ruff, mypy --strict, pytest with coverage gate, scenario replay), Dockerfile, demo web client.
