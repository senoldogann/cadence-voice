# Human-feel benchmark and one-command demo: design

Date: 2026-12-04. Status: approved by the author, being built.

## Intent

Cadence's claim is "it feels like talking to a person". Today the proof is spread over a dozen
one-off scripts in `local/` (`bench_speech_gate_silero.py`, `probe_addressee.py`,
`probe_midpause.py`, `probe_yield_live.py`, `bench_loop_e2e.py`, ...) and numbers in
`docs/LOCAL_VOICE.md`. Nobody outside can rerun them in one go, and no other open-source voice
framework publishes a number for "feels human". Two things change that:

1. **`cadence-bench`**: one command that replays a fixed set of recorded situations through a real
   voice session and prints a scorecard, Cadence on and Cadence off side by side.
2. **A one-command demo**: a newcomer talks to it within 5 minutes with nothing but a free Gemini key.

## Goals

- One command, one scorecard (Markdown + JSON), the same metrics every run, comparable over time.
- The baseline is the same model without Cadence (bare Gemini Live with Google's own turn
  detection, no speech gate, no listening sounds, stock persona), so the gain is Cadence's alone.
- Metrics, each with p50/p95 or a count out of n:
  - **false cut-in**: noises (cough, sneeze, click, keyboard, knock) that stop or cut the voice;
  - **mid-pause cut-in**: a speaker pausing 0.6 / 1.0 s mid-sentence gets answered before the end;
  - **barge-in duck**: first word to the voice going quiet;
  - **yield resume**: after a short "evet / hı hı" under the voice, it continues without restarting;
  - **side talk answered**: lines for someone else in the room that get a reply; and lines for the
    agent that get none;
  - **dead air during work**: longest silence while a slow tool (a canned 8 s task) runs;
  - **reply first audio**: user stops to first reply audio;
  - **listening sound**: user stops to first sound, when one is due.
- Turkish first, English second (same scenes, both languages).
- Runs on a laptop without stressing it: one session at a time, `nice`, a `--quick` subset (~3 min).

## Non-goals

- Comparing against Pipecat or LiveKit in this round (each needs its own stack and keys; a later
  adapter can plug into the same harness).
- A leaderboard site, a hosted service, or judging voice quality (TTS naturalness) by model.
- New behaviour in Cadence itself: this measures, it does not tune.

## Anti-goals

- A benchmark that only Cadence can win because its scenes were picked after tuning. Scenes are
  fixed in a versioned manifest; changing one bumps the bench version, old scores are not compared.
- Numbers presented as measured when they are simulated. Each metric says which it is.
- Shipping audio we may not redistribute.

## Constraints

- **Audio licences.** ESC-50 noises are CC BY-NC: not bundled; downloaded on first run with
  their checksums and cited. FLEURS speech (CC BY 4.0) may be bundled or fetched. The scripted
  Turkish lines are spoken by macOS voices or by recordings with an explicit open licence.
- **Free tier.** A full run must fit Gemini Live's free quota; the run prints how many sessions
  and minutes it used.
- The live path needs a network and a key; the scorecard says the date, model id and machine.

## Approaches considered

1. **Live replay through the real bridge (chosen).** Each scene is audio played into the running
   page's WebSocket as a virtual microphone (as `bench_loop_e2e.py` already does), with the
   server's event log timing every step. Measures what a user gets; costs free-tier minutes and
   carries network noise, so each scene runs 3 times and p50/p95 are reported.
2. **Offline simulation only.** Replay the recorded event streams through the policy with a fake
   model. Fast, free and deterministic (the 53 JSON scenarios already do this for the core) but it
   cannot measure the model's own timing or what it says to side talk. Kept as the CI part.
3. **Human panel.** People rate recorded calls. The true measure of "feels human", but slow and
   not reproducible; left for later.

## The demo

- `uvx --from "cadence-voice[voice] @ git+https://github.com/senoldogann/cadence-voice" cadence-voice --gemini --open`
  installs straight from GitHub without a package release (the exact extras it needs are not
  verified yet). To build: ask for `GEMINI_API_KEY` when it is missing instead of failing; it
  then opens the page and talks only (no tool). A `--demo-work` flag adds a fake 6 s "look it up" tool so the newcomer
  hears the progress lines and the hand-back.
- A README section "Try it in 2 minutes" at the top, with that one line.
- A 60-second side-by-side video (Cadence off / on: a cough, a "hı hı", an interruption, side
  talk), made from the bench's own recordings so the video and the numbers are the same events.

## Decided by the author

- Direction: benchmark + one-command demo first (2026-12-04).

## Calls made by Dot (check these)

- Baseline = bare Gemini Live, not other frameworks, for this round.
- Live replay is the benchmark; offline scenarios stay as the CI gate.
- The demo installs from GitHub, not PyPI (earlier rule: no package publishing without the author).

- Build it as written (2026-12-04).
- No PyPI for now: installing from GitHub is enough (2026-12-04).
- The video and the scripted lines use macOS voices only, no human recording (2026-12-04).

## Left to the builder

- The scene manifest format, the scorecard layout, how `--quick` picks its subset, retries on
  network errors, and where results are kept (`bench/results/<date>-<model>.json`).
