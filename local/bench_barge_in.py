"""Interruption latency of the local voice server, measured with a virtual microphone.

    uv run python -m cadence.local --tts tone --test-controls --port 18780 &
    uv run python local/bench_barge_in.py                 # 20 interruptions with a macOS `say` voice
    uv run python local/bench_barge_in.py --wav speech.wav  # your own 16 kHz mono recording

The client plays the part of the page: it streams "microphone" audio in real time (20 ms frames)
over the WebSocket, asks the server to speak (test control), then starts talking over it. The
reported time runs from the first speech sample the client sends to the ``stop`` message
arriving back: detector (about 64 ms of speech to be sure it is speech, plus the 32 ms window
it falls in), model, event loop and the socket. The page then empties its playback queue within
one render quantum (about 3 ms) and the speaker's own latency (about 13 ms on the built-in
output) follows; neither is included.

The virtual microphone has no echo, no noise and one clean voice. It measures the pipeline, not
a room: the real-microphone test is the one that decides.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import statistics
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import aiohttp

FRAME_SAMPLES = 320  # 20 ms at 16 kHz
SENTENCE = "Dur, bir saniye, bir şey sormam gerekiyor."


def render_speech(voice: str) -> bytes:
    """16 kHz mono s16le audio of ``SENTENCE`` with the leading silence cut off."""
    with tempfile.TemporaryDirectory() as folder:
        aiff, wav = Path(folder) / "s.aiff", Path(folder) / "s.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), SENTENCE], check=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
            check=True,
        )
        return trim(read_wav(wav))


def read_wav(path: Path) -> bytes:
    with wave.open(str(path)) as handle:
        if (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) != (16000, 1, 2):
            raise SystemExit("need a 16 kHz mono 16-bit WAV")
        return handle.readframes(handle.getnframes())


def trim(pcm: bytes) -> bytes:
    """Drop the silence before the first loud sample, so that t=0 is the onset of speech."""
    samples = memoryview(pcm).cast("h")
    for index, value in enumerate(samples):
        if abs(value) > 1500:
            return pcm[index * 2 :]
    raise SystemExit("the recording has no speech")


async def stream(
    ws: aiohttp.ClientWebSocketResponse, pcm: bytes, *, stop: asyncio.Event | None = None
) -> float | None:
    """Send ``pcm`` in 20 ms frames at real time. Returns the clock of the first frame."""
    started: float | None = None
    step = FRAME_SAMPLES * 2
    deadline = time.perf_counter()
    for offset in range(0, len(pcm), step):
        if started is None:
            started = time.perf_counter()
        await ws.send_bytes(pcm[offset : offset + step].ljust(step, b"\0"))
        deadline += 0.02
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
        if stop is not None and stop.is_set():
            break
    return started


async def one_round(ws: aiohttp.ClientWebSocketResponse, speech: bytes) -> float | None:
    stopped_at: list[float] = []
    stop_event, speaking = asyncio.Event(), asyncio.Event()

    async def reader() -> None:
        async for message in ws:
            if message.type == aiohttp.WSMsgType.BINARY:
                speaking.set()
            elif message.type == aiohttp.WSMsgType.TEXT and '"stop"' in message.data:
                stopped_at.append(time.perf_counter())
                stop_event.set()
                return

    task = asyncio.create_task(reader())
    await ws.send_str('{"type":"say","text":"x"}')
    await asyncio.wait_for(speaking.wait(), 5)
    await stream(ws, bytes(FRAME_SAMPLES * 2 * 50))  # one second of silence: the agent is speaking
    started = await stream(ws, speech, stop=stop_event)
    try:
        await asyncio.wait_for(stop_event.wait(), 2.0)
    except TimeoutError:
        task.cancel()
        return None
    await stream(ws, bytes(FRAME_SAMPLES * 2 * 50))  # let the detector close the turn
    task.cancel()
    return (stopped_at[0] - started) * 1000 if started else None


async def main_async(args: argparse.Namespace) -> None:
    speech = trim(read_wav(Path(args.wav))) if args.wav else render_speech(args.voice)
    latencies: list[float] = []
    missed = 0
    async with (
        aiohttp.ClientSession() as session,
        session.ws_connect(f"http://127.0.0.1:{args.port}/ws") as ws,
    ):
        await ws.receive()  # hello
        for _ in range(args.rounds):
            result = await one_round(ws, speech)
            if result is None:
                missed += 1
            else:
                latencies.append(result)
            await asyncio.sleep(0.3)
    if not latencies:
        raise SystemExit("no interruption was detected")
    ordered = sorted(latencies)
    p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
    print(
        f"first speech sample -> stop message: median {statistics.median(latencies):.0f} ms, "
        f"p95 {p95:.0f}, best {ordered[0]:.0f}, worst {ordered[-1]:.0f} "
        f"(n={len(latencies)}, missed {missed}, load {os.getloadavg()[0]:.1f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--port", type=int, default=18780)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--voice", default="Yelda", help="macOS `say` voice for the interruption")
    parser.add_argument("--wav", help="16 kHz mono 16-bit WAV to use instead of `say`")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
