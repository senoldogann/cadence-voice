# Review guide

What a reviewer checks in a change to this repository. A change that breaks a **blocking** rule is sent back; the rest are comments.

## Blocking

1. **The core stays pure.** Nothing under `events`, `actions`, `policy`, `pace`, `markers`, `locales`, `coordinator`, `settings`, `providers/spec` imports LiveKit or aiohttp, reads a clock, opens files or sockets, or uses randomness other than through a seedable `MarkerPicker`. Time only arrives inside events; the environment is read only in `Settings.from_env`.
2. **No language string outside `locales/`.** No Turkish or English phrase, lexicon, prompt, tool description or instruction that reaches the model or the user in `policy.py`, `coordinator.py`, `agent.py`, `backend.py` or elsewhere. Log messages and command-line output for developers are exempt, and so is test data that is not product copy (`tests/`, `scenarios/`, `tools/e2e_call.py`, the bench's scenes in `src/cadence/bench/scenes_v*.json`), and the host copy of the examples (`examples/`), which stands for a project's own. The browser client (`static/cadence-voice.js`) holds no language: its words come from `LiveCopy.listening`.
3. **Every behavior change has a scenario.** A new or changed decision comes with a scenario in `tools/generate_scenarios.py` (and the regenerated JSON) that failed before the change.
4. **Decisions return reasons.** A new gate in `policy.py` (or a new `_trace` in the coordinator) returns a distinct `reason`, and a scenario asserts it. `test_every_decision_reason_is_pinned_by_at_least_one_scenario` enforces this.
5. **`make check` is green:** ruff, `ruff format --check`, `mypy --strict`, pytest with the coverage gate, scenario replay.
6. **No secret, transcript or personal data** in code, tests, scenarios, logs or docs. Scenario texts are invented.
7. **The adapter stays thin.** Judgment lives in the core; `agent.py` translates and executes. New logic in `agent.py` needs a reason in the PR description.

## Should

- Names are English, descriptive, and carry units (`_s`, `_ms`, `_wps`).
- New settings are validated in `Settings.__post_init__`, documented in the README table when user-facing, and listed in `.env.example` when they matter.
- Errors from the outside world (bot backend, TTS) degrade gracefully and never crash a call; they are logged without the user's words.
- Async code cancels what it starts (see `ask_with_slow_callback`).
- Docs change with behavior: README, `docs/ARCHITECTURE.md`, `docs/EVALUATION.md`.
- Claims about live behavior say whether they were verified on a real call.
