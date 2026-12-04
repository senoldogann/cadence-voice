"""A pipeline built from a chain really falls over to the next provider (scripted fakes)."""

import logging
import time

import pytest
from livekit import rtc
from livekit.agents import Agent, AgentSession, llm, stt, tts
from livekit.agents._exceptions import APIConnectionError
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN
from livekit.plugins import silero

from cadence.locales import TURKISH
from cadence.providers import build
from cadence.providers.build import build_pipeline
from cadence.providers.spec import Kind
from cadence.settings import Settings


@pytest.fixture(scope="module")
def vad():
    return silero.VAD.load()


# --------------------------------------------------------------------------- language model


class _Stream(llm.LLMStream):
    def __init__(self, owner, *, chat_ctx, tools, conn_options, error, label):
        super().__init__(owner, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._error, self._label = error, label

    async def _run(self):
        if self._error is not None:
            raise self._error
        delta = llm.ChoiceDelta(role="assistant", content=f"answer from {self._label}")
        self._event_ch.send_nowait(llm.ChatChunk(id="c", delta=delta))


class FakeLLM(llm.LLM):
    def __init__(self, label, error=None):
        super().__init__()
        self.name, self.error, self.calls = label, error, 0

    @property
    def model(self):
        return self.name

    @property
    def provider(self):
        return "fake"

    def chat(
        self,
        *,
        chat_ctx,
        tools=None,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls=NOT_GIVEN,
        tool_choice=NOT_GIVEN,
        extra_kwargs=NOT_GIVEN,
    ):
        self.calls += 1
        return _Stream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            error=self.error,
            label=self.name,
        )


async def ask(model):
    context = llm.ChatContext()
    context.add_message(role="user", content="merhaba")
    text = ""
    async with model.chat(chat_ctx=context) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                text += chunk.delta.content
    return text


def llm_pipeline(vad, monkeypatch, primary, backup):
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "openai"), lambda *_: primary)  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "ollama"), lambda *_: backup)  # type: ignore[arg-type]
    cfg = Settings(llm="openai:primary, ollama:backup", stt="local:x", tts="local:y")
    return build_pipeline(cfg, TURKISH, vad, {"OPENAI_API_KEY": "k"})


@pytest.mark.parametrize(
    "error", [APIConnectionError("down"), RuntimeError("blew up")], ids=["api-error", "any-error"]
)
async def test_a_failing_primary_language_model_hands_over_to_the_next(vad, monkeypatch, error):
    primary, backup = FakeLLM("PRIMARY", error), FakeLLM("BACKUP")
    pipeline = llm_pipeline(vad, monkeypatch, primary, backup)
    assert isinstance(pipeline.llm, llm.FallbackAdapter)
    assert await ask(pipeline.llm) == "answer from BACKUP"
    assert primary.calls >= 1  # it was tried first
    assert backup.calls == 1


async def test_once_the_primary_is_marked_down_the_next_request_is_not_delayed(
    vad, monkeypatch, caplog
):
    primary, backup = FakeLLM("PRIMARY", APIConnectionError("down")), FakeLLM("BACKUP")
    pipeline = llm_pipeline(vad, monkeypatch, primary, backup)
    with caplog.at_level(logging.WARNING, logger="cadence.providers"):
        await ask(pipeline.llm)
        started = time.perf_counter()
        assert await ask(pipeline.llm) == "answer from BACKUP"
        assert time.perf_counter() - started < 2.0  # no retry of the primary in front of the user
    assert "llm provider fake/PRIMARY is unavailable; using the next one" in caplog.text


async def test_a_real_agent_session_answers_through_the_backup(vad, monkeypatch):
    pipeline = llm_pipeline(
        vad, monkeypatch, FakeLLM("PRIMARY", APIConnectionError("down")), FakeLLM("BACKUP")
    )
    async with AgentSession(llm=pipeline.llm) as session:
        await session.start(Agent(instructions="test"))
        result = await session.run(user_input="merhaba")
    texts = [
        getattr(event.item, "text_content", None)
        for event in result.events
        if hasattr(event, "item")
    ]
    assert "answer from BACKUP" in texts


# --------------------------------------------------------------------------- text to speech


class _Chunked(tts.ChunkedStream):
    async def _run(self, output_emitter):
        if self._tts.fails:
            raise APIConnectionError("tts down")
        output_emitter.initialize(
            request_id="r", sample_rate=self._tts.sample_rate, num_channels=1, mime_type="audio/pcm"
        )
        output_emitter.push(b"\x01\x00" * int(self._tts.sample_rate * 0.2))
        output_emitter.flush()


class FakeTTS(tts.TTS):
    def __init__(self, rate, fails):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=rate, num_channels=1
        )
        self.fails = fails

    @property
    def model(self):
        return f"fake-{self.sample_rate}"

    @property
    def provider(self):
        return "fake"

    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return _Chunked(tts=self, input_text=text, conn_options=conn_options)


async def test_text_to_speech_falls_over_and_the_audio_keeps_one_sample_rate(vad, monkeypatch):
    monkeypatch.setitem(build.REGISTRY, (Kind.TTS, "cartesia"), lambda *_: FakeTTS(24000, True))  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.TTS, "openai"), lambda *_: FakeTTS(22050, False))  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "ollama"), lambda *_: FakeLLM("x"))  # type: ignore[arg-type]
    cfg = Settings(llm="ollama:x", stt="local:x", tts="cartesia:a, openai:b")
    env = {"CARTESIA_API_KEY": "k", "OPENAI_API_KEY": "k"}
    pipeline = build_pipeline(cfg, TURKISH, vad, env)
    frames = []
    async with pipeline.tts.synthesize("merhaba") as stream:
        async for event in stream:
            frames.append(event.frame)
    assert frames
    assert {frame.sample_rate for frame in frames} == {24000}  # the backup is resampled


# --------------------------------------------------------------------------- speech to text


class FakeSTT(stt.STT):
    def __init__(self, label, fails):
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self.name, self.fails = label, fails

    @property
    def model(self):
        return self.name

    @property
    def provider(self):
        return "fake"

    async def _recognize_impl(self, buffer, *, language=NOT_GIVEN, conn_options):
        if self.fails:
            raise APIConnectionError("stt down")
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="tr", text=f"heard by {self.name}")],
        )


async def test_speech_to_text_falls_over(vad, monkeypatch):
    monkeypatch.setitem(build.REGISTRY, (Kind.STT, "openai"), lambda *_: FakeSTT("PRIMARY", True))  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.STT, "local"), lambda *_: FakeSTT("BACKUP", False))  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.LLM, "ollama"), lambda *_: FakeLLM("x"))  # type: ignore[arg-type]
    monkeypatch.setitem(build.REGISTRY, (Kind.TTS, "local"), lambda *_: FakeTTS(24000, False))  # type: ignore[arg-type]
    cfg = Settings(llm="ollama:x", stt="openai:a, local:b", tts="local:y")
    pipeline = build_pipeline(cfg, TURKISH, vad, {"OPENAI_API_KEY": "k"})
    event = await pipeline.stt.recognize(rtc.AudioFrame.create(16000, 1, 1600))
    assert event.alternatives[0].text == "heard by BACKUP"
