"""The brain of the local loop: a fast local model in front, Dot behind it for real work.

* ``OllamaBrain``: a small model on this Mac answers at once and keeps the short conversation.
* ``DotBrain``: the real Dot. One chat for the whole voice session (same memory, skills and
  tools). A Dot run takes seconds, so it speaks Dot's own one-line status while it works and
  the answer when it ends.
* ``RoutedBrain``: ``routing.needs_dot`` decides per request. Chat goes to the front model; a
  request for real work is acknowledged at once ("Hemen bakıyorum.") and goes to Dot, whose status
  and result follow in the same speech.

A brain is cancelled by closing its generator; that closes the HTTP stream and, for Dot, asks the
run to stop.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

import aiohttp

from .routing import needs_dot
from .sentences import PieceSplitter

log = logging.getLogger("cadence.local")

# Short on purpose: gemma3 re-reads its whole prompt every turn (sliding-window attention defeats
# Ollama's prefix cache), so every word of persona and history is paid for in time to first
# word (measured, ``local/bench_persona_length.py``: 61 words 850 ms, 26 words 450 to 600 ms).
FRONT_PERSONA = (
    "Sen Dot'sun, Türkçe sesli asistan. Samimi ol, 'sen' de. En fazla iki kısa cümle; tek "
    "kelimelik bir tepkiyle başla (Tabii, Bence, Evet). Emoji yok. Bilmediğini uydurma."
)

#: Added to every request sent to Dot: the answer is read aloud.
VOICE_NOTE = (
    "Bu istek sesli konuşmadan geldi: cevabın sesli okunacak, en fazla iki kısa cümle, "
    "markdown ve liste olmadan; uzun sonucu sohbete yaz, sesle sadece kısa özetini söyle."
)

#: What the user hears the moment a request goes to Dot, before Dot has said anything.
ACKNOWLEDGEMENTS = (
    "Hemen bakıyorum.",
    "Tamam, bir bakayım.",
    "Şimdi hallediyorum.",
    "Olur, bakıyorum.",
)


class Brain(Protocol):
    """Decides what to say. Yields the reply in speakable pieces, as they are ready."""

    def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        """``notes`` are one-off instructions for this reply (resume the interrupted point, the
        user's pace). Closing the generator stops the thinking."""
        ...


class OllamaBrain:
    """A local model through Ollama's chat API, streamed."""

    def __init__(
        self,
        model: str = "gemma3:4b",
        *,
        host: str = "http://127.0.0.1:11434",
        persona: str = FRONT_PERSONA,
        history_turns: int = 1,
        num_predict: int = 120,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._model = model
        self._host = host
        self._persona = persona
        self._history: list[dict[str, str]] = []
        self._history_turns = history_turns
        self._num_predict = num_predict
        self._session = session
        self._owned: aiohttp.ClientSession | None = None

    def _http(self) -> aiohttp.ClientSession:
        if self._session is not None:
            return self._session
        if self._owned is None:
            self._owned = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._owned

    async def warm_up(self) -> None:
        """Load the model into memory and keep it there, so the first answer is not 3 s late."""
        body = {"model": self._model, "messages": [], "keep_alive": "30m"}
        with contextlib.suppress(aiohttp.ClientError, TimeoutError):
            async with self._http().post(f"{self._host}/api/chat", json=body) as response:
                await response.read()

    async def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        turn = (
            user_text
            if not notes
            else f"{user_text}\n\n(Not, sesli okunmayacak: {' '.join(notes)})"
        )
        messages = [
            {"role": "system", "content": self._persona},
            *self._history[-2 * self._history_turns :],
            {"role": "user", "content": turn},
        ]
        body: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "keep_alive": "30m",
            "messages": messages,
            "options": {"num_predict": self._num_predict, "temperature": 0.6},
        }
        splitter = PieceSplitter(first_min_words=1, first_max_words=6)
        said: list[str] = []
        try:
            async with self._http().post(f"{self._host}/api/chat", json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    for piece in splitter.feed(chunk.get("message", {}).get("content", "")):
                        said.append(piece)
                        yield piece
                    if chunk.get("done"):
                        break
            for piece in splitter.flush():
                said.append(piece)
                yield piece
        finally:
            if said:  # what was actually handed to the mouth is what the conversation remembers
                self._history += [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": " ".join(said)},
                ]

    async def aclose(self) -> None:
        if self._owned is not None:
            await self._owned.close()


def default_dot_home() -> Path:
    return Path(os.environ.get("DOT_HOME", Path.home() / "Library/Application Support/Dot"))


class DotBrain:
    """Dot itself, over its local HTTP API (127.0.0.1:8765, bearer token from Dot's home)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8765/api",
        home: Path | None = None,
        mode: str | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._base = base_url
        self._home = home or default_dot_home()
        self._mode = mode
        self._thread_id: str | None = None
        self._session = session
        self._owned: aiohttp.ClientSession | None = None
        self._token: str | None = None

    def _http(self) -> aiohttp.ClientSession:
        if self._session is not None:
            return self._session
        if self._owned is None:
            self._owned = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
        return self._owned

    def _headers(self) -> dict[str, str]:
        if self._token is None:
            self._token = (self._home / "api-token").read_text().strip()
        return {"Authorization": f"Bearer {self._token}"}

    async def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        """Dot's status lines as it works, then its result in speakable pieces."""
        events = self._run(user_text, notes)
        try:
            async for kind, text in events:
                if kind != "tool":  # a call's name is no sentence to read out
                    yield text
        finally:
            await _aclose(events)

    async def work(
        self, request: str, on_status: Callable[[str], Awaitable[None]] | None = None
    ) -> str:
        """Dot's result as one text; each status line it says while it works goes to
        ``on_status`` as it comes (the voice tells the user what is happening meanwhile)."""
        result: list[str] = []
        events = self._run(request, [])
        try:
            async for kind, text in events:
                if kind in ("status", "tool"):
                    if on_status is not None:
                        await on_status(text)
                else:
                    result.append(text)
        finally:
            await _aclose(events)
        return " ".join(result).strip()

    async def _run(self, user_text: str, notes: list[str]) -> AsyncIterator[tuple[str, str]]:
        goal = f"{user_text}\n\n({' '.join([VOICE_NOTE, *notes])})"
        body: dict[str, Any] = {"goal": goal, "key": f"voice-{time.time_ns()}"}
        if self._thread_id:
            body["thread_id"] = self._thread_id
        if self._mode:
            body["mode"] = self._mode
        http = self._http()
        async with http.post(f"{self._base}/runs", json=body, headers=self._headers()) as response:
            response.raise_for_status()
            run = await response.json()
        run_id: str = run["id"]
        self._thread_id = run.get("thread_id") or self._thread_id
        finished = False
        try:
            async for event, data in self._events(run_id):
                if event in ("first_words", "narration") and data.get("text"):
                    yield "status", str(data["text"])
                elif event == "narration" and data.get("tool"):
                    # Dot's narration names the call, not a sentence (its apps write the line):
                    # for a voice that rephrases it, never for one that reads it out.
                    yield "tool", tool_line(data)
                elif event == "run_finished" or (
                    event == "tool_call"
                    and data.get("tool") == "finish"
                    and isinstance(data.get("args"), dict)
                    and str(data["args"].get("answer") or "").strip()
                ):
                    # The run's answer is final when it calls finish; run_finished follows only
                    # after Dot's goal check, ~8 s later in a measured mail check (2026-12-03).
                    # The run is left to end on its own (finished: no cancel).
                    finished = True
                    if event == "tool_call":
                        result = str(data["args"]["answer"]).strip()
                    else:
                        result = str(data.get("result") or "").strip()
                    if result:
                        splitter = PieceSplitter()
                        for piece in [*splitter.feed(result + " "), *splitter.flush()]:
                            yield "result", piece
                    return
        finally:
            if not finished:  # the user cut in: stop the run, do not let it work on unseen
                with contextlib.suppress(aiohttp.ClientError, TimeoutError):
                    await http.post(f"{self._base}/runs/{run_id}/cancel", headers=self._headers())

    async def _events(self, run_id: str) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        url = f"{self._base}/runs/{run_id}/stream"
        async with self._http().get(url, headers=self._headers()) as response:
            response.raise_for_status()
            kind = ""
            async for raw in response.content:
                line = raw.decode().rstrip("\n")
                if line.startswith("event:"):
                    kind = line[6:].strip()
                elif line.startswith("data:") and kind:
                    payload = json.loads(line[5:])
                    data = payload.get("data", {})
                    yield kind, data if isinstance(data, dict) else {}
                    kind = ""

    async def aclose(self) -> None:
        if self._owned is not None:
            await self._owned.close()


class RoutedBrain:
    """Chat goes to the front model; a request for real work is acknowledged at once and goes to
    Dot, whose status and result follow in the same speech."""

    def __init__(
        self,
        front: Brain,
        deep: Brain,
        needs_dot: Callable[[str], bool] = needs_dot,
        acknowledgements: tuple[str, ...] = ACKNOWLEDGEMENTS,
    ) -> None:
        self._front = front
        self._deep = deep
        self._needs_dot = needs_dot
        self._acks = itertools.cycle(acknowledgements)

    async def warm_up(self) -> None:
        """Load whatever either brain loads, so the first answer is not the slow one."""
        for brain in (self._front, self._deep):
            warm = getattr(brain, "warm_up", None)
            if warm is not None:
                await warm()

    async def aclose(self) -> None:
        for brain in (self._front, self._deep):
            close = getattr(brain, "aclose", None)
            if close is not None:
                await close()

    async def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        source = self._deep if self._needs_dot(user_text) else self._front
        if source is self._deep:
            yield next(self._acks)
        pieces = source.reply(user_text, notes)
        try:
            async for piece in pieces:
                yield piece
        finally:
            await _aclose(pieces)


def tool_line(data: dict[str, Any]) -> str:
    """Dot's ``narration`` event (``{"tool": ..., "args": {one key: what it is about}}``) as a short
    line: "mail_search: invoice". MCP prefixes go; the subject is cut to 80 characters."""
    tool = str(data.get("tool", "")).rsplit("__", 1)[-1]
    args = data.get("args")
    about = next(iter(args.values()), "") if isinstance(args, dict) and args else ""
    about = " ".join(str(about).split())[:80]
    return f"{tool}: {about}" if about else tool


async def _aclose(generator: AsyncIterator[Any]) -> None:
    aclose = getattr(generator, "aclose", None)
    if aclose is not None:
        with contextlib.suppress(Exception):
            await aclose()
