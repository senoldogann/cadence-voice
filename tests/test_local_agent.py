"""``VoiceAgent.local``: what it refuses and what one connection is made of (no model, no GPU)."""

import asyncio
import dataclasses
import threading
from collections.abc import AsyncIterator, Iterator

import pytest

from cadence.local import agent as agent_module
from cadence.local.apple import AppleSpeechToText
from cadence.local.mlx_brain import MlxBrain, MlxEngine, MlxRuntime
from cadence.locales import voice_en, voice_tr
from cadence.locales.live import LiveCopy, LocalCopy
from cadence.markers import MarkerFunction
from cadence.voice import VoiceAgent


async def drop_bytes(data: bytes) -> None:
    pass


async def drop_text(text: str) -> None:
    pass


class SilentVoice:
    def __init__(self) -> None:
        self.closed = False

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        yield b"\x00\x00"

    async def aclose(self) -> None:
        self.closed = True


class TinyEngine:
    """Enough of ``MlxEngine`` for the runtime's first pass: no weights, no GPU."""

    loads = 0

    def load(self) -> None:
        TinyEngine.loads += 1

    def encode(self, messages: list[dict[str, str]]) -> list[int]:
        return [1, 2, 3]

    def stream(self, ids: list[int], max_tokens: int) -> Iterator[tuple[str, int]]:
        yield "Hi", 4

    def offset(self) -> int:
        return 4


class Edges:
    """The agent's heavy edges, replaced: what was made, and a gate to hold Smart Turn's load."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.voices: list[SilentVoice] = []
        self.languages: list[tuple[str, str | None]] = []
        self.runtimes: list[MlxRuntime] = []
        self.runtime_made = asyncio.Event()
        self.smart_turn = threading.Event()
        self.smart_turn.set()
        self.smart_turn_error: Exception | None = None
        monkeypatch.setattr(agent_module, "pocket_voice", self.voice)
        monkeypatch.setattr(agent_module, "MlxEngine", lambda model: TinyEngine())
        monkeypatch.setattr(agent_module, "MlxRuntime", self.runtime)
        monkeypatch.setattr(agent_module, "fetch_model", self.fetch)
        monkeypatch.setattr(agent_module, "SmartTurn", lambda path: lambda samples: 1.0)

    def voice(self, language: str, voice: str | None) -> SilentVoice:
        self.languages.append((language, voice))
        made = SilentVoice()
        self.voices.append(made)
        return made

    def runtime(self, engine: MlxEngine, copy: LocalCopy) -> MlxRuntime:
        made = MlxRuntime(engine, copy)
        self.runtimes.append(made)
        self.runtime_made.set()
        return made

    def fetch(self) -> str:
        self.smart_turn.wait(timeout=2)
        if self.smart_turn_error is not None:
            raise self.smart_turn_error
        return "smart-turn.onnx"


@pytest.fixture
def edges(monkeypatch: pytest.MonkeyPatch) -> Edges:
    return Edges(monkeypatch)


def test_a_copy_without_a_local_persona_is_refused() -> None:
    with pytest.raises(ValueError, match="no local persona"):
        VoiceAgent.local(dataclasses.replace(voice_en.COPY, local=None))


def test_a_language_the_local_engine_does_not_speak_is_refused() -> None:
    with pytest.raises(ValueError, match="'de-DE'"):
        VoiceAgent.local(dataclasses.replace(voice_en.COPY, language_code="de-DE"))


def test_a_conversation_needs_the_agent_loaded() -> None:
    agent = VoiceAgent.local(voice_en.COPY)
    with pytest.raises(RuntimeError, match="load"):
        agent.conversation(drop_bytes, drop_text)


@pytest.mark.parametrize(
    ("copy", "dictation", "opener"),
    [(voice_en.COPY, "en-US", "well"), (voice_tr.COPY, "tr-TR", "şey")],
)
async def test_one_connection_hears_thinks_and_reacts_in_the_copys_language(
    edges: Edges, copy: LiveCopy, dictation: str, opener: str
) -> None:
    agent = VoiceAgent.local(copy)
    await agent.load()
    conversation = agent.conversation(drop_bytes, drop_text)
    assert edges.languages == [(dictation[:2], None)]
    assert opener in agent._clips

    stt = conversation._stt
    assert isinstance(stt, AppleSpeechToText)
    assert stt._locale == dictation
    brain = conversation._brain
    assert isinstance(brain, MlxBrain)
    assert brain._copy is copy.local
    assert conversation._listening is copy.listening
    assert opener in conversation._locale.markers[MarkerFunction.OPENER]
    await agent.aclose()


async def test_two_connections_get_their_own_brain_on_one_set_of_weights(edges: Edges) -> None:
    agent = VoiceAgent.local(voice_en.COPY)
    await agent.load()
    first = agent.conversation(drop_bytes, drop_text)._brain
    second = agent.conversation(drop_bytes, drop_text)._brain
    assert first is not second
    assert len(edges.runtimes) == 1
    await agent.aclose()


async def test_loads_at_the_same_time_make_one_voice_and_one_model(edges: Edges) -> None:
    agent = VoiceAgent.local(voice_en.COPY)
    await asyncio.gather(agent.load(), agent.load())
    assert len(edges.voices) == 1
    assert len(edges.runtimes) == 1
    await agent.aclose()


async def test_closing_while_loading_waits_and_leaves_nothing_loaded(edges: Edges) -> None:
    edges.smart_turn.clear()
    agent = VoiceAgent.local(voice_en.COPY)
    load = asyncio.create_task(agent.load())
    await asyncio.wait_for(edges.runtime_made.wait(), timeout=2)
    close = asyncio.create_task(agent.aclose())
    await asyncio.sleep(0.05)
    assert not close.done()  # it waits for the load instead of closing nothing
    edges.smart_turn.set()
    await asyncio.gather(load, close)
    assert not agent.loaded
    assert edges.voices[0].closed


async def test_a_failed_load_releases_the_voice_and_the_model(edges: Edges) -> None:
    edges.smart_turn_error = OSError("no network for Smart Turn")
    agent = VoiceAgent.local(voice_en.COPY)
    with pytest.raises(OSError, match="Smart Turn"):
        await agent.load()
    assert not agent.loaded
    assert edges.voices[0].closed
    assert edges.runtimes[0].pool._shutdown
