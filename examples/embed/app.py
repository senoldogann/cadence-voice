"""A project of your own with a voice in it: your page at /, the voice mounted at /voice.

    uv run python examples/embed/app.py      # GEMINI_API_KEY in the environment or .env
    open http://127.0.0.1:8790

``work`` stands for your application: here it answers from a dict; in a real project it calls
your database, your agent or your API. The voice says short progress lines while it runs.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv

from cadence import VoiceAgent
from cadence.locales import voice_en

ORDERS = {"1042": "shipped on Monday, arrives Thursday", "1043": "waiting for stock"}


async def work(request: str, on_status: Callable[[str], Awaitable[None]] | None = None) -> str:
    if on_status is not None:
        await on_status("looking the order up")
    await asyncio.sleep(1.0)  # a slow backend
    found = [f"order {number}: {state}" for number, state in ORDERS.items() if number in request]
    return "; ".join(found) or "no order number in the request"


COPY = dataclasses.replace(
    voice_en.COPY,
    persona=(
        "You are the voice assistant of a small web shop. Talk briefly, warmly and naturally. "
        "When asked about an order, call ask_shop; never make the result up."
    ),
    tool_name="ask_shop",
    tool_description="Look an order up by its number. Returns the order's state.",
)


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(Path(__file__).with_name("index.html"))


def main() -> None:
    load_dotenv(".env")
    app = web.Application()
    app.router.add_get("/", index)
    VoiceAgent(COPY, work=work).mount(app, "/voice")
    web.run_app(app, host="127.0.0.1", port=8790)


if __name__ == "__main__":
    main()
