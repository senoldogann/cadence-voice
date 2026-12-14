"""English Pocket TTS with a fake streaming model. No torch or model files needed."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import aclosing
from typing import TYPE_CHECKING

import numpy as np
import pytest

from cadence.local.pocket import PocketEnglishTTS, Samples
from cadence.locales import voice_en

if TYPE_CHECKING:
    from cadence.local.pocket import _VoiceState


class FakeEnglishModel:
    sample_rate = 24_000

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.state: _VoiceState = {}
        self.calls: list[tuple[str, int, bool]] = []

    def get_state_for_audio_prompt(self, voice: str) -> _VoiceState:
        self.prompts.append(voice)
        return self.state

    def generate_audio_stream(
        self,
        model_state: _VoiceState,
        text_to_generate: str,
        *,
        frames_after_eos: int,
        copy_state: bool,
        stop: threading.Event,
    ) -> Iterator[Samples]:
        assert model_state is self.state
        assert not stop.is_set()
        self.calls.append((text_to_generate, frames_after_eos, copy_state))
        yield np.full(1920, 0.5, dtype=np.float32)
        yield from self.remaining_chunks(stop)

    def remaining_chunks(self, stop: threading.Event) -> Iterator[Samples]:
        yield np.full(1920, -0.5, dtype=np.float32)


@pytest.mark.parametrize("voice", ["alba", "marius"])
async def test_english_loads_once_per_voice_and_streams_pcm(voice: str) -> None:
    model = FakeEnglishModel()
    loads: list[int] = []

    def loader() -> FakeEnglishModel:
        loads.append(threading.get_ident())
        return model

    async with aclosing(PocketEnglishTTS(voice, loader=loader)) as tts:
        assert not loads
        await tts.warm_up()
        first, second, pause = [chunk async for chunk in tts.synthesize("Good morning!")]
        await tts.keep_warm()

    assert len(loads) == 1
    assert loads[0] != threading.get_ident()
    assert model.prompts == [voice]
    assert model.calls == [
        (voice_en.TTS_WARMUP, 0, True),
        ("Good morning!", 0, True),
        (voice_en.TTS_WARMUP, 0, True),
    ]
    assert first == b"\xff\x3f" * 1920
    assert second == b"\x01\xc0" * 1920
    assert pause == bytes(round(24_000 * 0.28) * 2)


class WaitingModel(FakeEnglishModel):
    stopped = False

    def remaining_chunks(self, stop: threading.Event) -> Iterator[Samples]:
        # Block inside the model, where checking for cancellation between chunks cannot help.
        self.stopped = stop.wait(timeout=2)
        return iter(())


async def test_closing_english_stream_stops_the_model_mid_generation() -> None:
    model = WaitingModel()
    async with (
        aclosing(PocketEnglishTTS(loader=lambda: model)) as tts,
        aclosing(tts.synthesize("A long sentence")) as stream,
    ):
        assert await anext(stream)
    assert model.prompts == ["alba"]
    assert model.stopped


class ThreadedModel(FakeEnglishModel):
    """Like pocket-tts: after the stop, a frame or two still come, and the decoder thread is
    joined only once the stream has been read to its end."""

    joined = False

    def remaining_chunks(self, stop: threading.Event) -> Iterator[Samples]:
        stop.wait(timeout=2)
        yield np.full(1920, 0.25, dtype=np.float32)
        self.joined = True


async def test_a_stopped_english_piece_is_read_to_its_end_before_the_next_starts() -> None:
    model = ThreadedModel()
    async with aclosing(PocketEnglishTTS(loader=lambda: model)) as tts:
        async with aclosing(tts.synthesize("A long sentence")) as stream:
            assert await anext(stream)
        assert model.joined


async def test_cancelling_the_consumer_while_waiting_for_audio_stops_generation() -> None:
    model = WaitingModel()
    first_chunk = asyncio.Event()

    async def consume(tts: PocketEnglishTTS) -> None:
        async for _ in tts.synthesize("A long sentence"):
            first_chunk.set()

    async with aclosing(PocketEnglishTTS(loader=lambda: model)) as tts:
        task = asyncio.create_task(consume(tts))
        await asyncio.wait_for(first_chunk.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert model.stopped


async def test_english_rejects_the_wrong_rate_before_preparing_the_voice() -> None:
    model = FakeEnglishModel()
    model.sample_rate = 48_000
    async with aclosing(PocketEnglishTTS(loader=lambda: model)) as tts:
        with pytest.raises(RuntimeError, match=r"48000 Hz.*24000 Hz"):
            await tts.warm_up()
    assert not model.prompts
