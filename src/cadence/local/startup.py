"""Serve the local launch page while the standalone process prepares its engines."""

from __future__ import annotations

import asyncio
import contextlib
import webbrowser
from html import escape
from typing import TYPE_CHECKING

from aiohttp import web
from aiohttp.typedefs import Handler

from ..locales import voice_en, voice_tr
from .server import STATIC

if TYPE_CHECKING:
    from .agent import LocalVoiceAgent


def launch_app(agent: LocalVoiceAgent, test_controls: bool) -> web.Application:
    """Only standalone servers bind early. Embedded apps still load during startup."""
    language = agent._language
    copy = {"en": voice_en, "tr": voice_tr}[language]
    page = (
        (STATIC / "preparing.html")
        .read_text(encoding="utf-8")
        .replace("{{language}}", language)
        .replace("{{preparing}}", escape(copy.PREPARING))
        .replace("{{failed}}", escape(copy.LOAD_FAILED))
    )

    @web.middleware
    async def readiness(request: web.Request, handler: Handler) -> web.StreamResponse:
        if agent.loaded:
            return await handler(request)
        headers = {"Cache-Control": "no-store"}
        if request.path == "/":
            return web.Response(text=page, content_type="text/html", headers=headers)
        return web.json_response({"ok": False}, status=503, headers=headers)

    app = agent._routes(test_controls)
    app.middlewares.append(readiness)
    return app


async def serve_local(
    agent: LocalVoiceAgent, host: str, port: int, open_page: bool, test_controls: bool
) -> None:
    """Bind before opening the browser. Startup errors propagate to the terminal."""
    runner = web.AppRunner(launch_app(agent, test_controls), handle_signals=True)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        url = f"http://{host}:{port}"
        print(f"Loading voice at {url} (the first start downloads about 3 GB)...", flush=True)
        loop = asyncio.get_running_loop()
        started = loop.time()
        async with asyncio.TaskGroup() as group:
            if open_page:
                group.create_task(asyncio.to_thread(webbrowser.open, url))
            await agent.load()
            print(f"Local models ready in {loop.time() - started:.2f} s.", flush=True)
        print(f"Voice ({agent.copy.language_code}) is on {url}. Ctrl+C stops it.", flush=True)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def run_local_server(
    agent: LocalVoiceAgent, host: str, port: int, open_page: bool, test_controls: bool
) -> None:
    """Release sockets and workers on Ctrl+C and SIGTERM."""
    with contextlib.suppress(KeyboardInterrupt, web.GracefulExit):
        asyncio.run(serve_local(agent, host, port, open_page, test_controls))
