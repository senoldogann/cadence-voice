"""A scripted slow task: the demo's fake lookup (``--demo-work``) and the bench's canned tool.

It does nothing real. It waits ``seconds``, says each status line on the way (evenly spaced) and
returns ``result``, so a newcomer hears what Cadence does while real work runs: a short progress
line instead of silence, then the hand-back.
"""

from __future__ import annotations

import asyncio

from ..locales.live import LiveCopy
from .gemini_live import StatusSink, WorkHandler

DEMO_SECONDS = 6.0


def scripted_work(seconds: float, status: tuple[str, ...], result: str) -> WorkHandler:
    async def run(request: str, on_status: StatusSink | None = None) -> str:
        step_s = seconds / (len(status) + 1)
        for line in status:
            await asyncio.sleep(step_s)
            if on_status is not None:
                await on_status(line)
        await asyncio.sleep(step_s)
        return result

    return run


def demo_work(copy: LiveCopy, seconds: float = DEMO_SECONDS) -> WorkHandler:
    """The fake lookup in the copy's language (``LiveCopy.demo_status`` / ``demo_result``)."""
    if not copy.demo_result:
        raise ValueError("this LiveCopy has no demo lines (demo_status, demo_result)")
    return scripted_work(seconds, copy.demo_status, copy.demo_result)
