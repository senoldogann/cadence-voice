"""The fast front model, in process on MLX, with the whole conversation kept in its KV cache.

Why not Ollama: ``gemma3`` re-reads its entire prompt on every turn there (sliding-window
attention defeats the prefix cache), 1.9 ms per token, so every word of persona and history was
paid for again and the first word came after about 450 ms. Here the attention state of everything
said so far stays in memory; a turn only feeds the *new* tokens (about 20: the user's words and the
chat-template marks). Measured on an M4 (``local/probe_mlx_cache.py``): first token 140 ms whether
the conversation is 100 or 470 tokens long. The persona must fit below the idle compaction threshold
with room for recent exchanges, or every turn triggers compaction.

The cache is matched to each new prompt token by token. Whatever differs (an answer the user did
not hear to the end, a note) is cut off the end of the cache and re-read; everything before it is
kept. One worker thread owns the model: MLX is not thread safe and a second turn must wait for
the first to stop anyway.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from ..locales.voice_tr import LOCAL_PERSONA
from .sentences import PieceSplitter

log = logging.getLogger("cadence.local")

DEFAULT_REPO = "mlx-community/gemma-3-4b-it-4bit"

# The persona (``persona.py``) is read once into the cache, so it can be as long as it needs.

#: The sliding-window layers of gemma3 keep 1024 tokens. Past that their cache wraps and can no
#: longer be cut back, so the whole conversation would be re-read (2.5 s). Stay well under it.
MAX_CONTEXT_TOKENS = 900
#: After a reply, if the conversation is longer than this, it is cut and re-read at once, in the
#: idle time before the user speaks again, so that no turn pays for it.
IDLE_COMPACT_TOKENS = 650
#: When the conversation outgrows that, keep this many tokens of the newest exchanges.
KEEP_TOKENS = 250


class Engine(Protocol):
    """What the brain needs of the model. The real one is ``MlxEngine``; tests use a fake."""

    def load(self) -> None: ...

    def encode(self, messages: list[dict[str, str]]) -> list[int]: ...

    def trim(self, count: int) -> None: ...

    def reset(self) -> None: ...

    def offset(self) -> int: ...

    def stream(self, ids: list[int], max_tokens: int) -> Iterator[tuple[str, int]]:
        """Feed ``ids`` after what the cache holds and yield ``(text, token)`` as they come."""
        ...


class MlxEngine:  # pragma: no cover - needs the model and a GPU; measured, see the docs
    """gemma3 4B (4-bit) through ``mlx-lm`` with one persistent prompt cache."""

    def __init__(self, repo: str = DEFAULT_REPO, temperature: float = 0.5) -> None:
        self._repo = repo
        self._temperature = temperature
        self._model: Any = None
        self._tokenizer: Any = None
        self._cache: Any = None
        self._sampler: Any = None

    def load(self) -> None:
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        loaded = load(self._repo)
        self._model, self._tokenizer = loaded[0], loaded[1]
        self._sampler = make_sampler(temp=self._temperature)
        self._cache = make_prompt_cache(self._model)

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        ids = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        return list(ids)

    def trim(self, count: int) -> None:
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

        if count and can_trim_prompt_cache(self._cache):
            trim_prompt_cache(self._cache, count)
        elif count:
            self.reset()

    def reset(self) -> None:
        from mlx_lm.models.cache import make_prompt_cache

        self._cache = make_prompt_cache(self._model)

    def offset(self) -> int:
        return int(self._cache[0].offset)

    def stream(self, ids: list[int], max_tokens: int) -> Iterator[tuple[str, int]]:
        from mlx_lm import stream_generate

        for response in stream_generate(
            self._model,
            self._tokenizer,
            ids,
            max_tokens=max_tokens,
            sampler=self._sampler,
            prompt_cache=self._cache,
        ):
            yield response.text, int(response.token)


class MlxBrain:
    """``Brain`` over an ``Engine``: streams speakable pieces, keeps the conversation cached."""

    def __init__(
        self,
        engine: Engine | None = None,
        *,
        persona: str = LOCAL_PERSONA,
        max_tokens: int = 100,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        keep_tokens: int = KEEP_TOKENS,
        idle_compact_tokens: int = IDLE_COMPACT_TOKENS,
    ) -> None:
        self._engine = engine or MlxEngine()
        self._persona = persona
        self._max_tokens = max_tokens
        self._max_context = max_context_tokens
        self._keep_tokens = keep_tokens
        self._idle_compact = idle_compact_tokens
        self._background: set[asyncio.Task[None]] = set()
        self._history: list[dict[str, str]] = []
        self._cached: list[int] = []  # the tokens the cache holds, in order
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-brain")
        self._lock = asyncio.Lock()
        self._loaded = False

    # --- life cycle ----------------------------------------------------------------------------

    async def warm_up(self) -> None:
        """Load the model, compile its kernels and read the persona into the cache."""
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._pool, self._warm_up)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._engine.load()
            self._loaded = True

    def _warm_up(self) -> None:
        self._ensure_loaded()
        ids = self._engine.encode(self._messages("Merhaba"))
        self._advance(ids, threading.Event(), 1, None)  # reads the persona; the word is dropped

    async def aclose(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # --- prompt and cache ----------------------------------------------------------------------

    def _messages(self, user: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self._persona},
            *self._history,
            {"role": "user", "content": user},
        ]

    def _advance(
        self,
        ids: list[int],
        stop: threading.Event,
        limit: int,
        on_text: Callable[[str], None] | None,
    ) -> None:
        """Bring the cache to ``ids`` (cut what differs, read what is new), then generate up to
        ``limit`` tokens, handing each piece of text to ``on_text``."""
        common = 0
        for have, want in zip(self._cached, ids, strict=False):
            if have != want:
                break
            common += 1
        common = min(common, len(ids) - 1)  # the last prompt token must be fed to get the next
        self._engine.trim(len(self._cached) - common)
        held = self._engine.offset()  # a cache that cannot be cut starts over: believe the engine
        common = min(common, held)
        self._cached = self._cached[:common]
        generated: list[int] = []
        for text, token in self._engine.stream(ids[common:], limit):
            generated.append(token)
            if on_text is not None:
                on_text(text)
            if stop.is_set():
                break
        self._cached = (ids + generated)[: self._engine.offset()]

    # --- the brain -----------------------------------------------------------------------------

    async def reply(self, user_text: str, notes: list[str]) -> AsyncIterator[str]:
        turn = user_text if not notes else f"{user_text}\n\n(Not: {' '.join(notes)})"
        async with self._lock:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[object] = asyncio.Queue()
            stop = threading.Event()
            splitter = PieceSplitter(first_min_words=3, first_max_words=8)
            said: list[str] = []

            def put(item: object) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, item)

            def work() -> None:
                try:
                    self._ensure_loaded()  # a reply that comes first is slow once, not broken
                    ids = self._engine.encode(self._messages(turn))
                    if self._trim_history_if_needed(len(ids)):
                        ids = self._engine.encode(self._messages(turn))
                    self._advance(ids, stop, self._max_tokens, put)
                except Exception as error:
                    put(error)
                finally:
                    put(None)

            job = loop.run_in_executor(self._pool, work)
            try:
                while (item := await queue.get()) is not None:
                    if isinstance(item, Exception):
                        raise item
                    assert isinstance(item, str)
                    for piece in splitter.feed(item):
                        said.append(piece)
                        yield piece
                for piece in splitter.flush():
                    said.append(piece)
                    yield piece
            finally:
                stop.set()
                with contextlib.suppress(Exception):
                    await asyncio.shield(job)
                if said:  # what the mouth was given is what the conversation remembers
                    self._history += [
                        {"role": "user", "content": turn},
                        {"role": "assistant", "content": " ".join(said)},
                    ]
                    task = loop.create_task(self._compact_when_idle())
                    self._background.add(task)
                    task.add_done_callback(self._background.discard)

    async def _compact_when_idle(self) -> None:
        """Cut the conversation back and re-read what is kept while nobody is waiting."""
        async with self._lock:  # a turn that starts meanwhile waits for it, which is rare
            loop = asyncio.get_running_loop()
            with contextlib.suppress(Exception):
                await loop.run_in_executor(self._pool, self._compact)

    def _compact(self) -> None:
        if len(self._engine.encode(self._messages("x"))) <= self._idle_compact:
            return
        self._trim_history_if_needed(self._max_context + 1)
        # The prompt of the next turn starts with everything that is kept: read that part now.
        first, second = (
            self._engine.encode(self._messages("A")),
            self._engine.encode(self._messages("B")),
        )
        shared = 0
        for one, other in zip(first, second, strict=False):
            if one != other:
                break
            shared += 1
        if shared:
            self._advance(first[:shared], threading.Event(), 1, None)

    def _trim_history_if_needed(self, prompt_tokens: int) -> bool:
        """Forget the oldest exchanges once the conversation outgrows the cache budget, down to a
        floor, so that it happens once in a while and not at every turn."""
        if prompt_tokens <= self._max_context:
            return False
        persona_only = len(self._engine.encode([{"role": "system", "content": self._persona}]))
        while len(self._history) >= 2:
            del self._history[:2]
            if len(self._engine.encode(self._messages("x"))) <= persona_only + self._keep_tokens:
                break
        return True
