"""Time to first token of language models, with the real persona prompt of the chosen locale.

First-audio latency is mostly this number, so pick the model by measuring it, not by reputation:

    uv run python tools/measure_llm_ttft.py anthropic:claude-haiku-5-5 inference:openai/gpt-4.1-mini

Each model is asked the same question several times over one connection. The first run includes
connection set-up ("cold"); the median of the rest ("warm") is what a long call experiences.
Numbers depend on your network and machine: re-measure where the agent will run.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from typing import Any

from dotenv import load_dotenv
from livekit.agents import llm
from livekit.agents.utils import http_context

from cadence.locales import get_locale
from cadence.providers.build import REGISTRY
from cadence.providers.spec import Kind, parse_spec
from cadence.settings import Settings


async def first_token_ms(model: Any, persona: str, question: str) -> float:
    context = llm.ChatContext()
    context.add_message(role="system", content=persona)
    context.add_message(role="user", content=question)
    started = time.perf_counter()
    async with model.chat(chat_ctx=context) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                return (time.perf_counter() - started) * 1000
    raise RuntimeError("the model produced no text")


async def run(specs: list[str], runs: int) -> None:
    cfg = Settings.from_env()
    locale = get_locale(cfg.language)
    question = locale.probe_phrase
    async with http_context.open():
        for text in specs:
            spec = parse_spec(Kind.LLM, text)
            try:
                model = REGISTRY[(Kind.LLM, spec.vendor)](spec, cfg, locale)
                samples = [
                    await first_token_ms(model, locale.persona, question) for _ in range(runs)
                ]
            except Exception as exc:
                print(f"{text:42s} failed: {type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
                continue
            warm = samples[1:] or samples
            print(
                f"{text:42s} cold {samples[0]:6.0f} ms | warm median {statistics.median(warm):6.0f} ms"
                f" (best {min(warm):.0f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("models", nargs="+", help="vendor:model, as in CADENCE_LLM")
    parser.add_argument("--runs", type=int, default=4, help="requests per model (default 4)")
    args = parser.parse_args()
    load_dotenv(".env")
    asyncio.run(run(args.models, max(args.runs, 2)))


if __name__ == "__main__":
    main()
