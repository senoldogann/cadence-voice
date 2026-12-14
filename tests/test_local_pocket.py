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
from cadence.local.pocket import PocketTurkishTTS, pause_after, shape_edges, to_pcm16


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


def tone(ms: int) -> np.ndarray:
    return np.full(ms, 0.1, dtype=np.float32)  # at 1000 Hz: one sample per millisecond


def hush(ms: int) -> np.ndarray:
    return np.zeros(ms, dtype=np.float32)


def test_a_sentence_end_gets_a_longer_pause_than_a_comma_and_a_cut_phrase_none() -> None:
    sentence, clause = pause_after("Merhaba."), pause_after("Evet,")
    assert sentence > clause > 0
    assert pause_after('"Tamam!"') == pause_after("Sahi mi? ") == pause_after("Bekle…") == sentence
    assert pause_after("Şöyle:") == pause_after("Yani;") == clause
    assert pause_after("Bugün hava") == pause_after("") == 0.0


def test_the_quiet_around_a_piece_becomes_the_pause_asked_for() -> None:
    raw = [hush(180), tone(300), hush(50), tone(200), hush(400)]
    *sound, pause = shape_edges(raw, 1000, 0.25)
    body = np.concatenate(sound)
    # 20 ms before the first sound, both stretches with their own gap, 60 ms after the last
    assert len(body) == 20 + 300 + 50 + 200 + 60
    assert not body[:20].any()
    assert body[20] > 0
    assert len(pause) == 250
    assert not pause.any()


def test_a_phrase_cut_in_the_middle_ends_with_its_sound() -> None:
    shaped = np.concatenate(list(shape_edges([tone(100), hush(200)], 1000, 0.0)))
    assert len(shaped) == 100 + 60


def test_a_piece_with_no_sound_yields_nothing() -> None:
    assert list(shape_edges([hush(500)], 1000, 0.28)) == []


def test_shaping_does_not_depend_on_how_the_audio_arrives() -> None:
    audio = np.concatenate([hush(95), tone(333), hush(47), tone(121), hush(300)])
    whole = np.concatenate(list(shape_edges([audio], 1000, 0.1)))
    for size in (7, 80, 500):
        parts = [audio[start : start + size] for start in range(0, len(audio), size)]
        assert np.array_equal(np.concatenate(list(shape_edges(parts, 1000, 0.1))), whole)


def test_to_pcm16_scales_and_clips() -> None:
    pcm = to_pcm16(np.array([0.0, 0.5, 1.0, 2.0, -3.0], dtype=np.float32))
    assert struct.unpack("<5h", pcm) == (0, 16383, 32767, 32767, -32767)


async def test_streams_pieces_in_order_with_voice_options() -> None:
    model = FakeModel()
    tts = PocketTurkishTTS("male_1", emotion="sakin", seed=3, loader=lambda: model)
    *chunks, pause = [chunk async for chunk in tts.synthesize("Merhaba, nasılsın?")]
    assert len(chunks) == 5
    assert all(len(chunk) == 1920 * 2 for chunk in chunks)
    assert pause == bytes(round(protocol.SPEAKER_RATE * 0.28) * 2)  # a sentence ended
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
        assert len(other) == 5  # four of sound, then the pause after the sentence
    finally:
        await paused.aclose()
        await tts.aclose()
