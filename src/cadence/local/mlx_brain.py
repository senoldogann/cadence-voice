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

What is left to read after an early prefix is often a handful of tokens, and that is the one size
MLX is slow at: on the same M4 three to nine tokens take 0.12 to 0.69 s, ten to sixteen take
0.09 s (``local/bench_feed_batch.py``). Such a read is widened with the tokens before it
(``FAST_BATCH_TOKENS``).

A model that has not run for a while is put away by macOS when other programs want the memory,
and its next pass waits until it is back. ``keep_warm`` is such a pass with nothing to say; the
conversation runs it while nobody speaks, so that the wait does not fall into a turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from ..locales.live import LocalCopy
from .sentences import PieceSplitter

log = logging.getLogger("cadence.local")

DEFAULT_REPO = "mlx-community/gemma-3-4b-it-4bit"

#: The sliding-window layers of gemma3 keep 1024 tokens. Past that their cache wraps and can no
#: longer be cut back, so the whole conversation would be re-read (2.5 s). Stay well under it.
MAX_CONTEXT_TOKENS = 900
#: After a reply, if the conversation is longer than this, it is cut and re-read at once, in the
#: idle time before the user speaks again, so that no turn pays for it.
IDLE_COMPACT_TOKENS = 650
#: When the conversation outgrows that, keep this many tokens of the newest exchanges.
KEEP_TOKENS = 250
#: A read of three or more tokens is made at least this long. Below ten, MLX multiplies the
#: quantized weights one token at a time; from ten on it does so in one batch, which is faster
#: than five tokens were. Twelve puts every layer of gemma3 4B on the batch path.
FAST_BATCH_TOKENS = 12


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

        if self._model is None:
            loaded = load(self._repo)
            self._model, self._tokenizer = loaded[0], loaded[1]
        self._sampler = make_sampler(temp=self._temperature)
        # A server template contains only the initial prompt. MLX's own prompt cache
        # uses deepcopy to keep in-place attention updates local to the consumer.
        self._cache = (
            make_prompt_cache(self._model) if self._cache is None else copy.deepcopy(self._cache)
        )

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


def _messages(persona: str, history: list[dict[str, str]], user: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": persona},
        *history,
        {"role": "user", "content": user},
    ]


class MlxRuntime:
    """One server owns the weights and worker. Each socket gets its own sampler and KV cache.

    The persona is read once here, at startup; every brain made on this runtime speaks with it."""

    def __init__(self, engine: MlxEngine, copy: LocalCopy) -> None:
        self._engine = engine
        self.copy = copy
        self.prefix: tuple[int, ...] = ()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-server")

    async def start(self) -> None:
        self.prefix = await asyncio.get_running_loop().run_in_executor(self.pool, self._prepare)

    def _prepare(self) -> tuple[int, ...]:
        """Run the expensive first forward pass once, with no user input or history."""
        self._engine.load()
        ids = self._engine.encode(_messages(self.copy.persona, [], self.copy.warmup))
        tokens = [token for _, token in self._engine.stream(ids, 1)]
        return tuple((ids + tokens)[: self._engine.offset()])

    def new_engine(self) -> MlxEngine:
        # load() isolates the attention cache on the MLX worker before the first write.
        return copy.copy(self._engine)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class MlxBrain:
    """``Brain`` over an ``Engine``: streams speakable pieces, keeps the conversation cached."""

    def __init__(
        self,
        engine: Engine | MlxRuntime,
        *,
        copy: LocalCopy,
        max_tokens: int = 100,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        keep_tokens: int = KEEP_TOKENS,
        idle_compact_tokens: int = IDLE_COMPACT_TOKENS,
    ) -> None:
        self._engine: Engine
        if isinstance(engine, MlxRuntime):
            if engine.copy != copy:
                raise ValueError("a brain on a shared runtime speaks with the runtime's LocalCopy")
            self._engine = engine.new_engine()
            self._pool = engine.pool
            self._owns_pool = False
        else:
            self._engine = engine
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-brain")
            self._owns_pool = True
        self._copy = copy
        self._max_tokens = max_tokens
        self._max_context = max_context_tokens
        self._keep_tokens = keep_tokens
        self._idle_compact = idle_compact_tokens
        self._background: set[asyncio.Task[None]] = set()
        self._prefill: asyncio.Future[None] | None = None
        self._draft: asyncio.Future[None] | None = None
        self._history: list[dict[str, str]] = []
        self._cached: list[int] = list(engine.prefix) if isinstance(engine, MlxRuntime) else []
        self._lock = asyncio.Lock()
        self._loaded = False

    # --- life cycle ----------------------------------------------------------------------------

    async def warm_up(self) -> None:
        """Load the model, compile its kernels and read the persona into the cache.

        On a shared runtime the persona is already read. One token still goes through the
        model, so that it is back in memory while the page says it is connecting."""
        loop = asyncio.get_running_loop()
        if self._cached:
            await loop.run_in_executor(self._pool, self._touch)
        else:
            await loop.run_in_executor(self._pool, self._prime, self._copy.warmup)

    async def keep_warm(self) -> None:
        """Run one token through the model and leave the conversation as it was.

        Does nothing while a turn is using the model: that turn keeps it warm."""
        reading = self._prefill is not None and not self._prefill.done()
        if self._lock.locked() or reading or not self._cached:
            return
        await asyncio.get_running_loop().run_in_executor(self._pool, self._touch)

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._engine.load()
            self._loaded = True

    def _touch(self) -> None:
        """Feed the last cached token again and take out what it produced: every layer and the
        whole conversation are read, and the cache ends as it began."""
        self._ensure_loaded()
        held = list(self._cached)
        self._advance(held, threading.Event(), 1, None)
        self._engine.trim(self._engine.offset() - len(held))
        self._cached = held[: self._engine.offset()]

    def prime(self, partial: str) -> None:
        """Read a prefix once while dictation continues. The worker serializes all cache use."""
        if self._lock.locked() or self._prefill is not None:
            return
        loop = asyncio.get_running_loop()
        self._prefill = loop.run_in_executor(self._pool, self._prime, partial)

    def _prime(self, partial: str) -> None:
        self._ensure_loaded()
        ids = self._engine.encode(self._messages(partial))
        if len(ids) <= self._max_context:
            self._advance(ids, threading.Event(), 1, None)

    async def _finish_prefill(self) -> None:
        if self._prefill is not None:
            job, self._prefill = self._prefill, None
            await asyncio.shield(job)

    async def aclose(self) -> None:
        await self._finish_prefill()
        if self._owns_pool:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # --- prompt and cache ----------------------------------------------------------------------

    def _messages(self, user: str) -> list[dict[str, str]]:
        return _messages(self._copy.persona, self._history, user)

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
        if 2 < len(ids) - common < FAST_BATCH_TOKENS:
            common = max(0, len(ids) - FAST_BATCH_TOKENS)  # re-read a few: faster than a short read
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

    @property
    def draft_ready(self) -> bool:
        """A complete draft is waiting at the commit gate. No audio has been released."""
        return self._draft is not None and self._draft.done()

    def reply(self, user_text: str, notes: list[str]) -> AsyncGenerator[str, None]:
        ready = asyncio.Event()
        ready.set()
        return self.reply_when_ready(user_text, notes, ready)

    async def reply_when_ready(
        self, user_text: str, notes: list[str], committed: asyncio.Event
    ) -> AsyncGenerator[str, None]:
        """Decode during dictation, but never remember a discarded draft as a real turn."""
        turn = self._copy.with_notes(user_text, notes)
        async with self._lock:
            await self._finish_prefill()
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[object] = asyncio.Queue()
            stop = threading.Event()
            # The first piece is what the user waits for, so it is cut short (3 words at most).
            # A canned exact answer is already free to produce: keep it whole, no mid-number cut.
            exact = (
                self._copy.exact_answer(user_text) if self._copy.exact_answer is not None else None
            )
            splitter = (
                PieceSplitter(first_min_words=1, first_max_words=18)
                if exact is not None
                else PieceSplitter(first_min_words=2, first_max_words=3)
            )
            said: list[str] = []

            def put(item: object) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, item)

            def work() -> None:
                try:
                    if exact is not None:
                        put(exact)
                        return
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
                self._draft = job
                try:
                    await committed.wait()
                finally:
                    self._draft = None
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

    async def keep_heard(self, spoken_text: str) -> None:
        """Replace the last generated answer with the portion estimated to have played.

        The next prompt goes through _advance, which trims the mismatched cache suffix.
        Serialize with compaction so a worker cannot rewrite the history under us.
        """
        async with self._lock:
            if self._history and self._history[-1]["role"] == "assistant":
                self._history[-1] = {"role": "assistant", "content": spoken_text}

    async def _compact_when_idle(self) -> None:
        """Cut the conversation back and re-read what is kept while nobody is waiting."""
        async with self._lock:  # a turn that starts meanwhile waits for it, which is rare
            loop = asyncio.get_running_loop()
            with contextlib.suppress(Exception):
                await loop.run_in_executor(self._pool, self._compact)

    def _compact(self) -> None:
        if not self._loaded or len(self._engine.encode(self._messages("x"))) <= self._idle_compact:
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
        persona_only = len(self._engine.encode([{"role": "system", "content": self._copy.persona}]))
        while len(self._history) >= 2:
            del self._history[:2]
            if len(self._engine.encode(self._messages("x"))) <= persona_only + self._keep_tokens:
                break
        return True
