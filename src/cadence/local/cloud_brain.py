"""A cloud front model through the LiveKit Inference gateway (the project key in ``.env``).

Never the default: the words of the conversation leave this Mac. It exists because a 4B model on
this machine answers fast but talks like a 4B model: it invents a day it never had, and answers
the previous question. A mini-class cloud model keeps the whole history, follows the persona and
streams its first word in about half a second.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any

from .persona import PERSONA
from .sentences import PieceSplitter

log = logging.getLogger("cadence.local")

# Picked on 2026-12-03 by `local/bench_brain_quality.py` with the author's own spoken lines:
# first piece p50 517 ms (the fastest of three) and the most grounded answers after
# gemini-3.5-flash-lite (the most natural Turkish, but about 200 ms slower; `--model`).
DEFAULT_MODEL = "openai/gpt-4.1"


class LiveKitBrain:  # pragma: no cover - talks to the cloud; measured, see docs/LOCAL_VOICE.md
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        persona: str = PERSONA,
        history_turns: int = 12,
        first_min_words: int = 3,
    ) -> None:
        self._model = model
        self._persona = persona
        self._history: list[tuple[str, str]] = []
        self._turns = history_turns
        self._first_min_words = first_min_words
        self._llm: Any = None

    def _engine(self) -> Any:
        if self._llm is None:
            from livekit.agents import inference

            self._llm = inference.LLM(model=self._model)
        return self._llm

    async def warm_up(self) -> None:
        async for _ in self.reply("Merhaba", []):
            pass
        self._history.clear()

    async def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        from livekit.agents import llm

        turn = user_text if not notes else f"{user_text}\n\n(Not: {' '.join(notes)})"
        context = llm.ChatContext()
        context.add_message(role="system", content=self._persona)
        for role, text in self._history[-2 * self._turns :]:
            context.add_message(role=role, content=text)  # type: ignore[arg-type]
        context.add_message(role="user", content=turn)
        splitter = PieceSplitter(first_min_words=self._first_min_words, first_max_words=8)
        said: list[str] = []
        stream = self._engine().chat(chat_ctx=context)
        try:
            async for chunk in stream:
                if chunk.delta and chunk.delta.content:
                    for piece in splitter.feed(chunk.delta.content):
                        said.append(piece)
                        yield piece
            for piece in splitter.flush():
                said.append(piece)
                yield piece
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()
            if said:
                self._history += [("user", turn), ("assistant", " ".join(said))]

    async def aclose(self) -> None:
        if self._llm is not None:
            with contextlib.suppress(Exception):
                await self._llm.aclose()
