"""The Pocket TTS wrapper, with a fake model: no torch, no download, no load on the machine."""

from __future__ import annotations

import asyncio
import struct
import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from cadence.local import protocol
from cadence.local.pocket import PocketTurkishTTS, to_pcm16


class FakeModel:
    def __init__(
        self, pieces: int = 5, *, sample_rate: int = protocol.SPEAKER_RATE, delay: float = 0.0
    ) -> None:
        self.sample_rate = sample_rate
        self.pieces = pieces
        self.delay = delay
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.produced = 0

    def stream(self, text: str, **options: Any) -> Iterator[np.ndarray]:
        self.calls.append((text, options))
        for i in range(self.pieces):
            time.sleep(self.delay)
            self.produced += 1
            yield np.full(1920, 0.1 * (i + 1), dtype=np.float32)  # 80 ms


def test_to_pcm16_scales_and_clips() -> None:
    pcm = to_pcm16(np.array([0.0, 0.5, 1.0, 2.0, -3.0], dtype=np.float32))
    assert struct.unpack("<5h", pcm) == (0, 16383, 32767, 32767, -32767)


async def test_streams_pieces_in_order_with_voice_options() -> None:
    model = FakeModel()
    tts = PocketTurkishTTS("male_1", emotion="sakin", seed=3, loader=lambda: model)
    chunks = [chunk async for chunk in tts.synthesize("Merhaba, nasılsın?")]
    assert len(chunks) == 5
    assert all(len(chunk) == 1920 * 2 for chunk in chunks)
    assert struct.unpack("<h", chunks[0][:2])[0] < struct.unpack("<h", chunks[4][:2])[0]
    assert model.calls == [
        ("Merhaba, nasılsın?", {"voice": "male_1", "emotion": "sakin", "seed": 3})
    ]
    await tts.aclose()


async def test_leaving_early_stops_generation() -> None:
    model = FakeModel(pieces=200, delay=0.005)
    tts = PocketTurkishTTS(loader=lambda: model)
    stream = tts.synthesize("uzun bir cümle")
    first = await anext(stream)
    assert first
    await stream.aclose()  # what an interruption does
    produced = model.produced
    await asyncio.sleep(0.1)
    assert model.produced == produced  # it stopped, it did not run to 200
    assert produced < 200
    await tts.aclose()


async def test_one_synthesis_at_a_time() -> None:
    model = FakeModel(pieces=3, delay=0.01)
    tts = PocketTurkishTTS(loader=lambda: model)

    async def collect(text: str) -> list[bytes]:
        return [chunk async for chunk in tts.synthesize(text)]

    first, second = await asyncio.gather(collect("bir"), collect("iki"))
    assert len(first) == len(second) == 3
    assert [call[0] for call in model.calls] == ["bir", "iki"]
    await tts.aclose()


async def test_wrong_sample_rate_is_an_error_not_chipmunk_audio() -> None:
    tts = PocketTurkishTTS(loader=lambda: FakeModel(sample_rate=48_000))
    with pytest.raises(RuntimeError, match="48000 Hz"):
        _ = [chunk async for chunk in tts.synthesize("merhaba")]
    await tts.aclose()


async def test_warm_up_loads_once_and_renders_a_word() -> None:
    loads: list[int] = []
    model = FakeModel(pieces=1)

    def loader() -> FakeModel:
        loads.append(1)
        return model

    tts = PocketTurkishTTS(loader=loader)
    await tts.warm_up()
    _ = [chunk async for chunk in tts.synthesize("Selam")]
    assert loads == [1]
    assert [call[0] for call in model.calls] == ["Merhaba.", "Selam"]
    await tts.aclose()


async def test_keeping_warm_renders_the_short_word_again() -> None:
    model = FakeModel(pieces=1)
    tts = PocketTurkishTTS(loader=lambda: model)
    await tts.warm_up()
    await tts.keep_warm()
    assert [call[0] for call in model.calls] == ["Merhaba.", "Merhaba."]
    await tts.aclose()


def test_cloud_audio_at_another_rate_is_brought_to_the_speaker_rate() -> None:
    from cadence.local.cloud_tts import to_speaker_rate

    one_second_16k = np.zeros(16_000, dtype="<i2").tobytes()
    assert len(to_speaker_rate(one_second_16k, 16_000)) == protocol.SPEAKER_RATE * 2
    same = bytes(100)
    assert to_speaker_rate(same, protocol.SPEAKER_RATE) is same


async def test_paused_playback_does_not_block_another_connection() -> None:
    model = FakeModel(pieces=4)
    tts = PocketTurkishTTS(loader=lambda: model)
    paused = tts.synthesize("Once upon a time.")
    try:
        first = await anext(paused)
        async with asyncio.timeout(2):
            other = [chunk async for chunk in tts.synthesize("Good morning.")]
        assert [first, *[chunk async for chunk in paused]] == other
        assert len(other) == 4
    finally:
        await paused.aclose()
        await tts.aclose()
