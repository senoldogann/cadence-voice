.PHONY: install check test lint format typecheck eval scenarios dev web latency doctor local-up local-down voice voice-cartesia voice-best voice-best-male voice-gemini docker bench bench-quick

install:  ## create the virtualenv and install everything
	uv sync

check: lint typecheck test eval  ## everything CI runs

test:
	uv run pytest --cov=cadence --cov-fail-under=90

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

eval:  ## replay every scenario through the conversation core
	uv run cadence-eval

scenarios:  ## regenerate scenarios/*.json from tools/generate_scenarios.py
	uv run python tools/generate_scenarios.py

dev:  ## run the agent worker in development mode (needs keys in .env)
	uv run python -m cadence dev

web:  ## serve the demo page and token endpoint on http://127.0.0.1:8080
	uv run python examples/web-client/token_server.py

latency:  ## summarize metrics/latency.jsonl; exit code 1 when p95 breaks the budget
	uv run cadence-latency

doctor:  ## which providers will run, and (LIVE=1) whether they answer
	uv run cadence-doctor $(if $(LIVE),--live)

local-up:  ## start the local LiveKit server and speech server (docs/PROVIDERS.md)
	docker compose -f deploy/local/compose.yaml up -d
	deploy/local/pull_models.sh

local-down:
	docker compose -f deploy/local/compose.yaml down

voice-best:  ## best quality: cloud model + Cartesia Leyla (needs the LiveKit key in .env; words leave this Mac)
	uv run --extra local python -m cadence.local --open --cloud --voice leyla

voice-best-male:  ## the same with Cartesia Taylan, the male voice
	uv run --extra local python -m cadence.local --open --cloud --voice taylan

voice-gemini:  ## most human: Gemini Live speech to speech, talk only (free tier GEMINI_API_KEY in .env; mic audio leaves this machine)
	uv run --extra local python -m cadence.local --open --gemini

voice-gemini-dot:  ## the same, real work handed to a Dot daemon running on this Mac
	uv run --extra local python -m cadence.local --open --gemini --brain routed

voice-cartesia:  ## the same, with the Cartesia voice (cloud, uses the LiveKit key in .env; the text of replies leaves this Mac)
	uv run --extra local python -m cadence.local --open --tts cartesia

voice:  ## talk by voice, all on this Mac (macOS: Apple speech recognition; first run downloads gemma3 4B, 3.4 GB)
	uv run --extra local python -m cadence.local --open

bench:  ## cadence-bench: every scene, tr + en, 3 repetitions, Cadence off and on (GEMINI_API_KEY; ~40 min of free-tier sessions)
	nice -n 19 uv run cadence-bench

bench-quick:  ## the quick subset (~3 min): Turkish, one repetition per scene
	nice -n 19 uv run cadence-bench --quick

docker:
	docker build -t cadence-voice .
