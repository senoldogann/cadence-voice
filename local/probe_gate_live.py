"""Live probe of the speech gate through the running voice server (make voice-gemini): a cough
must get no answer, a spoken Turkish sentence must.

    .venv/bin/python local/probe_gate_live.py <cough.wav> <speech.wav> [--port 8780]

Both files 16 kHz mono 16-bit. Each is streamed in real time as 20 ms page frames, then 4 s of
silence; the probe reports gate messages, whether Dot started to speak and how soon after the
clip ended. Uses the free-tier Gemini session of the server (audio leaves this Mac).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave

import aiohttp

FRAME_BYTES = 640


def pcm(path: str) -> bytes:
    with wave.open(path) as f:
        return f.readframes(f.getnframes())


async def play(
    ws: aiohttp.ClientWebSocketResponse, audio: bytes, name: str, wait_s: float = 4.0
) -> None:
    events: list[str] = []
    spoke_at: float | None = None
    ended = 0.0
    heard: list[float] = []  # when audio from Dot arrived, after the clip ended

    async def listen() -> None:
        nonlocal spoke_at
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                if ended:
                    heard.append(time.monotonic() - ended)
                if spoke_at is None and ended:
                    spoke_at = time.monotonic()
                continue
            data = json.loads(message.data)
            if data["type"] in ("gate", "speech", "working"):
                events.append(
                    f"{data['type']}:{data.get('open', data.get('phase', data.get('on')))}"
                )

    reader = asyncio.create_task(listen())
    start = time.monotonic()
    silence = bytes(FRAME_BYTES)
    for i in range(0, len(audio), FRAME_BYTES):
        await ws.send_bytes(audio[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0"))
        await asyncio.sleep(max(0.0, start + (i // FRAME_BYTES + 1) * 0.02 - time.monotonic()))
    ended = time.monotonic()
    for i in range(int(wait_s * 50)):  # silence while Dot answers
        await ws.send_bytes(silence)
        await asyncio.sleep(max(0.0, ended + (i + 1) * 0.02 - time.monotonic()))
    reader.cancel()
    answer = (
        f"Dot answered {1000 * (spoke_at - ended):.0f} ms after the clip"
        if spoke_at
        else "no answer"
    )
    # the longest stretch without any audio from Dot, from its first sound to the end
    gaps = [b - a for a, b in zip(heard, [*heard[1:], wait_s], strict=False)]
    longest = f"; longest silence {max(gaps):.1f} s" if gaps else ""
    print(f"{name}: {answer}{longest}; events {events}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cough")
    parser.add_argument("speech")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--wait", type=float, default=4.0, help="seconds of silence after each")
    args = parser.parse_args()
    url = f"ws://127.0.0.1:{args.port}/ws"
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(url, origin=f"http://127.0.0.1:{args.port}") as ws,
    ):
        await asyncio.sleep(2)  # the Gemini session opens
        await play(ws, pcm(args.cough), "cough")
        await play(ws, pcm(args.speech), "speech", args.wait)


if __name__ == "__main__":
    asyncio.run(main())
