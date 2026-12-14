# Architecture

Cadence has two layers with one narrow seam between them.

```
              ┌────────────────────────────── core (pure Python) ──────────────────────────────┐
LiveKit  ──►  │  events ──► TurnCoordinator ──► actions                                         │  ──►  LiveKit
(adapter)     │                 │                                                               │      (adapter)
              │                 ├── policy   (whether, which; returns a reason with every verdict)│
              │                 ├── pace     (user speaking rate)                                │
              │                 └── locales  (phrases, prompts, lexicons per language)           │
              └─────────────────────────────────────────────────────────────────────────────────┘
```

## The core

| Module | Responsibility |
|---|---|
| `events.py` | Immutable input records (`UserSpeechStarted`, `UserTranscript`, `UserTurnCommitted`, ...). JSON round-trip for recording. |
| `actions.py` | Immutable output records: `Backchannel`, `Filler`, `Takeover`, `ContextNote` (one-shot resume instruction), `PaceChanged` (standing style). |
| `policy.py` | Pure decisions: `decide_backchannel`, `decide_filler`, `decide_resume`, `decide_pace_change`, `decide_takeover`. Each returns a verdict **and its reason**. |
| `coordinator.py` | `TurnCoordinator.handle(event) -> list[Action]`. Owns the per-turn state (floor held since, segment accumulation, backchannel budget, takeover gate, interrupted text, reply latencies); delegates every judgment to `policy`. Keeps a bounded `trace` of decisions, including the decisions *not* to act. A failing observer is logged and never blocks the actions. |
| `pace.py` | Moving average of words per second of actual speech. |
| `markers.py` | What a discourse marker is *for* (`MarkerFunction`), and `MarkerPicker`, which never repeats itself back to back. |
| `locales/` | Everything language-specific. No language string lives outside this package. |
| `settings.py` | One typed, validated, environment-overridable settings object. |

The core never reads a clock, opens a socket or plays a sound. The same event stream therefore always produces the same actions, which is what makes replay testing possible.

## The adapters

| Module | Responsibility |
|---|---|
| `agent.py` | Translates LiveKit events into core events, carries out core actions, builds the `AgentSession`. Deliberately thin. |
| `backchannel_audio.py` | Renders backchannel phrases once through the TTS (cached per worker process) and mixes a clip onto a background-audio track on demand. |
| `providers/` | `spec.py` (pure): which STT, LLM and TTS providers a call may use, as ordered `vendor:model` chains, resolved against the available credentials. `build.py`: turns a chain into LiveKit objects (one factory per vendor) and wraps several usable entries in LiveKit's `FallbackAdapter`. See [PROVIDERS.md](PROVIDERS.md). |
| `doctor.py` | `cadence-doctor`: what the configuration would run, whether local servers answer and, with `--live`, one real request per provider (including a TTS-to-STT loopback). |
| `backend.py` | The bridge to your bot system (`BotBackend` protocol, `HttpBackend`, `EchoBackend`, slow-call filler helper). |
| `recorder.py` | Observer that writes events and actions as JSONL; `load_events` reads them back. |
| `metrics.py` | Latency breakdown from LiveKit's per-message metrics, JSONL log, summary and CI gate. |
| `simulation.py` | The replay engine and the `cadence-eval` CLI. |
| `bench/` | `cadence-bench`: a versioned scene manifest, a virtual page that plays the user into a voice server's WebSocket, the bare Gemini Live baseline (`baseline.py`), scoring and the scorecard. Measures, never decides; see [EVALUATION.md](EVALUATION.md#4-cadence-bench-live-scenes-cadence-on-and-off). |

## Data flow of one user turn

1. VAD reports speech: `UserSpeechStarted`. The coordinator notes when the user took the floor and starts counting actual speech time.
2. STT emits a final segment: `UserTranscript(final=True)`, passed through untouched. The **core** decides what it means: if VAD has already closed the speech segment the turn is probably over and a reply is on its way, so nothing is done (`user_quiet`). Otherwise the segment is added to the clause being spoken (accumulated up to the end of the sentence, last 14 words).
3. The coordinator suppresses listening sounds and takeovers during apparent side talk. The flag clears on direct address or a new turn. For the remaining segments, `policy.decide_backchannel` checks, in order: enabled, agent silent, user held the floor long enough, per-turn cap, cooldown, clause long enough, not a question (clause *or* latest segment), then picks the function: empathy for bad news, interest for good news, otherwise continue. The first failing check is the recorded reason. If the clips are not rendered yet the decision is `no_audio` and no budget is spent.
4. A `Backchannel` action makes the adapter play the pre-rendered clip on the background track. The clip is stopped the moment the agent starts speaking.
5. The turn detector commits the turn: `UserTurnCommitted`. The coordinator may answer with a `Filler` (only if recent replies were slow), a `ContextNote` (the user cut the agent off) and a `PaceChanged` (the user's tempo class changed). The adapter says the filler, adds the note to this reply's context and updates the agent's standing instructions for a pace change.
6. When the reply finishes, LiveKit's message metrics become a `ReplyLatencyMeasured` event for the *next* turn. The value is the pipeline latency, never the end-to-end one when a filler played, so a filler cannot teach the policy that the system is slow. LiveKit splits the numbers over two messages: the assistant's report carries the LLM first-token and TTS first-byte times, the *user's* carries the end-of-turn delay; the adapter pairs them.
7. If the user keeps talking past the limit, LiveKit raises the turn-limit event. The core takes the floor once per monologue (`Takeover`); the adapter says the phrase without allowing interruption and asks the model to reply to the monologue's transcript with tools disabled.

## Turkish speech and playback

The listening rules in `locales/` distinguish cues that only suppress a brief listening sound from stronger evidence that should suppress an answer. LiveKit translates the latter into `StopResponse`. The default Gemini bridge checks the available transcript before first audio. With the optional name judge enabled, its verdict and timeout rules still govern name calls.

The Mac loop can hold playback after three consecutive 32 ms speech windows if at least one scores 0.9 or higher. Lower-confidence speech needs seven continuous windows (224 ms). If the sound dies away before confirmation, the next quiet window releases the hold without opening dictation. Confirmed speech keeps playback paused while Apple dictation resolves the overlap. It freezes the playback clock so the interruption note only includes words heard before the pause. A short affirmative or a clear aside resumes the queue. A correction discards it and receives a new answer. A standalone stop discards it silently. The transport-only session has no dictation and stops on confirmed speech.

People start to answer before the other has quite finished. Once the whole answer has been sent and 600 ms or less of it is left to play, a confirmed voice neither holds nor stops it. The answer plays out, the voice is an ordinary turn, and the reply to it follows the last word instead of cutting it. A sound too short to be confirmed is ignored there as anywhere else. Earlier in the answer an overlap is an interruption as described above.

A request to wait is not a stop. The server sends `pause`, the page holds its queue past its own quiet timer, and the synthesizer stops producing pieces for a listener who is not listening. While the answer waits, speech does not count as an interruption: an aside, a follow-up to it or a short agreement leaves the answer held and gets no sound. A request to go on resumes the same audio. Any other request discards it, and the model's history then holds only the words that were played, so a later question about the answer is not answered from text nobody heard.

The standalone local server binds before loading the models. Until all three workers finish preparing, the page polls for readiness and both `/health` and `/ws` return 503. Embedded apps still finish loading before accepting traffic. Pocket TTS, the MLX prompt and Smart Turn prepare concurrently. A failed load cancels the other tasks and closes the engines.

Named Pocket voices reuse short synthesized markers across restarts. The cache key includes the audio format revision, sample rate, language, voice, Pocket package versions and phrase. Files are replaced atomically. A missing file or a failed length or checksum check triggers synthesis of just that marker. Voice URLs and paths with extensions or separators use memory only.

The local server owns the speech synthesizer and the default MLX model. One MLX worker prepares the initial prompt at server startup. Each connection copies that attention cache before writing and keeps its own history. During dictation, MLX can read an early prefix once. Final text replaces any mismatched tokens. A read of three to eleven new tokens is widened to twelve with the tokens before it, because MLX takes several times longer over a short batch than over twelve. A draft cannot enter the history until the turn is committed. While nobody speaks, each conversation runs one token through its model and one short word through the synthesizer every two seconds and discards both. macOS puts an idle model away when other programs want the memory, and the next turn would otherwise wait for it to come back. A speech start on the wire coincides with the first synthesized audio chunk, so an abandoned draft never announces speech. The local Turkish assistant calculates simple whole-unit duration conversions directly and includes the result in conversation history.

The local adapter estimates when the detector will end the current pause. The coordinator applies its usual pace rule to a copy of the tracker at that time. Only the final turn updates the live tracker. A draft can be reused only when both the words and the instructions match at commit. A note about an interrupted answer belongs to one reply. An empty final retracts tentative words, even if a draft was already running.

Before playing an opener the adapter subtracts the elapsed time since speech ended from the median time to first reply audio. The clip must fit in the remaining time and be at most 400 ms. With no median yet, an active draft uses the configured opener threshold as its deadline. A completed MLX draft skips the opener altogether. These checks leave mid-sentence listening sounds and the detector's deadlines unchanged.

Pocket TTS pads what it speaks: about 180 ms of quiet before the first sound of every piece, and three to five more frames after its own end mark, where it sometimes makes a noise. The wrapper ends a piece at the end mark, keeps 20 ms before the first sound and at most 60 ms after the last one, and then adds a pause for the mark the text ends on: 280 ms after a sentence, 140 ms after a comma, nothing after a phrase that was cut early to start speaking sooner. That pause is digital silence in a chunk of its own. The session sends it only when more sound follows, so an answer stops being audible at its last word, and the pause counts as time heard but not as words heard.

The local MLX loop scores up to eight seconds of audio at each pause using Smart Turn. At a completion probability of 0.95 or higher it waits for 320 ms of quiet. Below 0.80 it holds the turn for up to 1,216 ms and allows a listening sound. Intermediate scores use the normal 448 ms. The times include the initial pause and are rounded to 32 ms detector windows. A clear aside or stop request keeps the normal deadline, even when dictation identifies it after scoring. An interruption already holding playback skips scoring. A resumed voice resets the deadline.

The coordinator remembers a clear Turkish aside for eight seconds. Only specific follow-up fragments can inherit it. They do not extend the deadline. The next ordinary request clears it, as does naming the assistant.

## Design decisions

**Backchannels live on their own audio track.** `session.say("mm-hmm")` would flip the agent to *speaking*, compete with the real reply, be treated as the agent talking over the user and end up in the chat history. A clip on the background track does none of that and has zero synthesis latency at play time.

**Fillers depend on measured latency, and on a latency the filler cannot inflate.** A filler before every answer is a delay, not a feature. The coordinator keeps the median of the last few reply latencies and only asks for a filler when that median exceeds the trigger; it needs two measurements first, so a cold start never produces one. LiveKit's end-to-end latency includes the playout of a filler that precedes the reply, so feeding it back would lock the filler on for good; the adapter feeds back the sum of the pipeline stages instead and skips turns where nothing trustworthy is available.

**Pace is a standing style, not a per-turn note.** Editing the turn context invalidates LiveKit's preemptive generation for that turn. A fast or slow talker would pay that on every turn, so the pace hint is announced only when the class changes and is written into the agent's instructions instead. The price: it takes effect from the next reply, not the one being prepared when the change is detected.

**Every decision carries a reason.** The reason ends up in `Coordinator.trace` and in scenario expectations, so "why did it stay silent here?" has an answer in logs and in tests, and a test reads the syntax tree to prove that no reason is left without a scenario.

**Negation has a direction.** English negates before the cue ("not tired"), Turkish after it ("yorgun değil", "sorun yok"); each locale declares its window, and a window never crosses a comma.

**Pace is measured on speech, not on the wall clock.** A thoughtful speaker who pauses between clauses is not a slow speaker. Speech time is summed over VAD segments.

**Stale turns are dropped.** A turn that never committed (noise, a false start) must not make the next turn look long. A gap longer than the maximum endpointing delay plus one second starts a new turn.

**Language is data.** `Locale` is a frozen dataclass that validates itself at construction. A new language cannot be registered half-finished.

## Extension points

- **New language:** [ADDING_A_LANGUAGE.md](ADDING_A_LANGUAGE.md).
- **New runtime** (another framework instead of LiveKit): rewrite `agent.py`; the core does not change.
- **New bot transport** (MCP, gRPC, in-process): implement `BotBackend.ask`.
- **New behavior:** add an event or action type, a pure function in `policy.py`, a branch in `TurnCoordinator`, and a scenario that pins it.

## Known limits

- Backchannel timing relies on STT final segments and VAD state. Clause boundaries without prosody are an approximation; a model trained on real Turkish dialogue would do better (see the roadmap in the README).
- Emotion detection is a stem lexicon, not a classifier. It errs toward the neutral "continue" sound.
- The interrupted text handed back to the model is an estimate of what the user *heard*: LiveKit does not expose the unspoken remainder, and for languages where Cartesia has no word timestamps (Turkish on `sonic` models) it is derived from the speaking rate. The prompt says "roughly".
- STT segments arrive at every small pause. Accumulation helps, but the first fragment of a split question can still earn a backchannel.
- A resume note edits the turn context and so costs that turn its preemptive reply.
- Live-call behavior (feel, echo, the 700 ms target) has not been measured yet.
