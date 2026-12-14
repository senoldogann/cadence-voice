"""End to end timing of the local voice loop, with a virtual microphone.

    nice -n 19 .venv/bin/python -m cadence.local --brain front --port 18781 &
    nice -n 19 .venv/bin/python local/bench_loop_e2e.py --port 18781

A macOS `say` voice (Yelda) plays the user: each sentence is streamed over the WebSocket in real
time, 20 ms per frame, like the page's microphone, followed by silence. Measured, per sentence:

  first sound   end of the user's speech  -> first audio byte of any kind (opener or answer)
  answer        end of the user's speech  -> first audio byte of the reply itself
  audible       end of the user's speech  -> first loud sample of the reply, from a speaker that
                plays every packet as soon as the one before it has ended
  barge-in      first sample of the user's interruption -> the playback pause request

"End of speech" is the last loud sample the client sent (trailing silence of the recording is
cut), so the endpointing delay of the detector is *inside* every number. No echo, no noise, one
clean voice: this measures the pipeline, not a room; the real microphone decides.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass, field

import aiohttp
import numpy as np

from cadence.bench.audio import speech
from cadence.local.protocol import SPEAKER_RATE

FRAME = 320  # 20 ms at 16 kHz
LOUD_RMS = 0.01  # a 10 ms window of the reply at or above this is heard
SENTENCES = [
    "Merhaba, bugün nasılsın?",
    "Yarın sabah erken kalkmam gerekiyor, ne önerirsin?",
    "Bir toplantıya hazırlanıyorum ama biraz gerginim.",
    "Sence hafta sonu için güzel bir plan ne olabilir?",
    "Bugün işte çok yoruldum, canım hiçbir şey yapmak istemiyor.",
    "Türkiye'nin başkenti neresidir, biliyor musun?",
    "Kahve mi çay mı içmeliyim şu an, karar veremedim.",
    "Çocukken en sevdiğin oyun neydi, hiç düşündün mü?",
]
BARGE_IN = "Dur dur, bir saniye, şunu sormam gerekiyor."


def render(voice: str, text: str) -> bytes:
    """16 kHz mono s16le of ``text``, trimmed and levelled (cadence-bench's lines, cached)."""
    return speech(text, voice)


def first_loud_s(pcm: bytes) -> float | None:
    """Seconds into a packet of speaker audio at which its first loud 10 ms window starts."""
    window = SPEAKER_RATE // 100
    samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32)
    count = len(samples) // window
    levels = np.sqrt(((samples[: count * window] / 32768).reshape(count, window) ** 2).mean(axis=1))
    loud = np.flatnonzero(levels >= LOUD_RMS)
    return float(loud[0]) * 0.01 if loud.size else None


@dataclass
class Result:
    first_sound_ms: float | None = None
    answer_ms: float | None = None
    audible_ms: float | None = None
    opener: bool = False
    log: list[str] = field(default_factory=list)


async def play(ws: aiohttp.ClientWebSocketResponse, pcm: bytes, stamp: dict[str, float]) -> None:
    """Send ``pcm`` in real time; records when the first and the last frame went out."""
    step = FRAME * 2
    deadline = time.perf_counter()
    for offset in range(0, len(pcm), step):
        now = time.perf_counter()
        stamp.setdefault("first", now)
        await ws.send_bytes(pcm[offset : offset + step].ljust(step, b"\0"))
        stamp["last"] = time.perf_counter()
        deadline += 0.02
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


async def silence(ws: aiohttp.ClientWebSocketResponse, seconds: float) -> None:
    deadline = time.perf_counter()
    for _ in range(int(seconds / 0.02)):
        await ws.send_bytes(bytes(FRAME * 2))
        deadline += 0.02
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


class Listener:
    """Reads everything the server sends and keeps the arrival times."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self.ws = ws
        self.audio: list[tuple[float, bool, int]] = []  # (time, inside a speech phase, bytes)
        self.loud_s: list[float | None] = []  # per packet: where its first loud window starts
        self.pauses: list[float] = []
        self.stops: list[float] = []
        self.speech_phase = False
        self.ready = asyncio.Event()
        self.speech_ended = asyncio.Event()
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        async for message in self.ws:
            now = time.perf_counter()
            if message.type == aiohttp.WSMsgType.BINARY:
                self.audio.append((now, self.speech_phase, len(message.data)))
                self.loud_s.append(first_loud_s(message.data))
            elif message.type == aiohttp.WSMsgType.TEXT:
                data = json.loads(message.data)
                if data["type"] == "state" and data["state"] == "listening":
                    self.ready.set()
                if data["type"] == "speech":
                    self.speech_phase = data["phase"] == "start"
                    if self.speech_phase:
                        self.speech_ended.clear()
                    else:
                        self.speech_ended.set()
                elif data["type"] == "gate" and data["open"]:
                    self.pauses.append(now)
                elif data["type"] == "stop":
                    self.stops.append(now)
                    self.speech_phase = False

    async def let_it_finish(self, ws: aiohttp.ClientWebSocketResponse, since: float) -> None:
        """Act as a listener who hears the whole reply: wait for the speech to end, then for the
        audio sent since ``since`` to have played (the server assumes a speaker that plays)."""
        deadline = time.perf_counter() + 25
        while not self.speech_ended.is_set() and time.perf_counter() < deadline:
            await silence(ws, 0.1)
        sounds = [(t, n) for t, _, n in self.audio if t >= since]
        if sounds:
            left = sounds[0][0] + sum(n for _, n in sounds) / 48000 - time.perf_counter()
            if left > 0:
                await silence(ws, left + 0.2)

    def playback_end(self, t0: float) -> float:
        """When a speaker that plays each packet as it arrives runs out of the audio sent since
        ``t0`` (``time.perf_counter`` seconds)."""
        free = t0
        for t, _, size in self.audio:
            if t >= t0:
                free = max(t, free) + size / (2 * SPEAKER_RATE)
        return free

    def since(self, t0: float) -> tuple[float | None, float | None, bool]:
        """(first sound, first reply sound, opener played) after ``t0``, in ms.

        Speech starts with the first synthesized chunk. Its size depends on the voice.
        """
        sounds = [(t, speaking) for t, speaking, _ in self.audio if t >= t0]
        first = (sounds[0][0] - t0) * 1000 if sounds else None
        answer = next(((t - t0) * 1000 for t, speaking in sounds if speaking), None)
        opener = bool(sounds) and not sounds[0][1]
        return first, answer, opener

    def audible_since(self, t0: float) -> float | None:
        """ms after ``t0`` until the reply is heard: the first loud window of its speech, played
        by a speaker that starts each packet when it arrives or when the one before it ends."""
        free = 0.0
        for (t, speaking, size), loud_s in zip(self.audio, self.loud_s, strict=True):
            if t < t0:
                continue
            start = max(t, free)
            free = start + size / (2 * SPEAKER_RATE)
            if speaking and loud_s is not None:
                return (start + loud_s - t0) * 1000
        return None


async def main_async(args: argparse.Namespace) -> None:
    sentences = [render(args.voice, text) for text in (args.say or SENTENCES)]
    barge = render(args.voice, BARGE_IN)
    turns: list[Result] = []
    pauses: list[float] = []
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"http://127.0.0.1:{args.port}/ws", max_msg_size=1 << 22) as ws,
    ):
        await ws.receive()  # hello
        listener = Listener(ws)
        await asyncio.wait_for(listener.ready.wait(), 90)
        for index, pcm in enumerate(sentences * args.rounds):
            stamp: dict[str, float] = {}
            listener.speech_ended.clear()
            await play(ws, pcm, stamp)
            end = stamp["last"]
            await silence(ws, args.wait)  # the reply comes during this silence
            await listener.let_it_finish(ws, end)
            first, answer, opener = listener.since(end)
            audible = listener.audible_since(end)
            turns.append(Result(first, answer, audible, opener))
            print(
                f"{index + 1:2d} first sound {first and round(first)} ms"
                f"{' (opener)' if opener else ''}, reply {answer and round(answer)} ms"
                f", audible {audible and round(audible)} ms",
                flush=True,
            )
            await asyncio.sleep(args.gap)
        # barge-in: make it talk, then talk over it
        for _ in range(args.barge_rounds):
            stamp = {}
            await play(ws, sentences[1] if len(sentences) > 1 else sentences[0], stamp)
            end_speech = time.perf_counter()
            deadline = end_speech + 6
            while time.perf_counter() < deadline:  # wait for the reply to be audible
                await silence(ws, 0.1)
                if any(t >= end_speech and speaking for t, speaking, _ in listener.audio):
                    break
            await silence(ws, 0.4)
            before = len(listener.pauses)
            stamp = {}
            await play(ws, barge, stamp)
            await silence(ws, 0.6)
            if len(listener.pauses) > before:
                pauses.append((listener.pauses[before] - stamp["first"]) * 1000)
                print(f"barge-in pause after {pauses[-1]:.0f} ms", flush=True)
            else:
                print("barge-in: no pause (the reply was not playing)", flush=True)
            await silence(ws, 1.0)
            await asyncio.sleep(args.gap)

    def report(name: str, values: list[float]) -> None:
        if not values:
            print(f"{name}: no data")
            return
        ordered = sorted(values)
        p95 = ordered[min(len(ordered) - 1, round(0.95 * len(ordered)) - 1)]
        print(
            f"{name}: p50 {statistics.median(values):.0f} ms, p95 {p95:.0f}, "
            f"min {ordered[0]:.0f}, max {ordered[-1]:.0f} (n={len(values)})"
        )

    print("---")
    report(
        "first sound after the user stops", [t.first_sound_ms for t in turns if t.first_sound_ms]
    )
    report(
        "first sound, turns with an opener",
        [t.first_sound_ms for t in turns if t.opener and t.first_sound_ms],
    )
    report("reply first sound", [t.answer_ms for t in turns if t.answer_ms])
    report("reply audible", [t.audible_ms for t in turns if t.audible_ms])
    report("barge-in pause request", pauses)
    print(
        f"turns {len(turns)}, openers {sum(t.opener for t in turns)}, load {os.getloadavg()[0]:.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=18781)
    parser.add_argument("--voice", default="Yelda")
    parser.add_argument(
        "--say", action="append", help="user sentence (repeatable); replaces the built-in ones"
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--barge-rounds", type=int, default=4)
    parser.add_argument("--wait", type=float, default=5.0, help="seconds of silence per turn")
    parser.add_argument("--gap", type=float, default=0.5)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
