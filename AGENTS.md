# Working on Cadence

- Install with `uv sync --frozen --python 3.12`. Node runs the browser client tests.
- Run `make check` for the full suite. Individual targets are `make lint`, `make typecheck`, `make test` and `make eval`.
- Start local Turkish voice with `uv run python -m cadence.local --port 8780` on Apple silicon. The first run downloads the models. The standalone page opens during loading. Wait for HTTP 200 on `/health` before connecting a session.
- Follow [REVIEW.md](REVIEW.md). Edit replay cases in `tools/generate_scenarios.py` and regenerate them with `make scenarios`.
- Use the local loop for keyless audio checks. Gemini sends microphone audio to Google.
