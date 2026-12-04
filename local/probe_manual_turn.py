"""Does ending the turn ourselves make Gemini Live answer sooner?

    nice -n 19 .venv/bin/python local/probe_manual_turn.py --turns 6

The same `say` sentences go straight to Gemini Live twice: once with Google's own end-of-turn
detection (``automaticActivityDetection`` as the bridge sets it), once with it disabled and an
``activityStart`` / ``activityEnd`` pair around the speech, the end sent the moment the speech
ends (what a local end-of-turn model does, minus its few ms). Measured: last audio byte sent
-> first audio byte back. Also reports whether a new ``activityStart`` while the model speaks
interrupts it (manual mode has no server-side barge-in otherwise).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import statistics
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import SENTENCES, render

from cadence.local import gemini_live

FRAME = 640  # 20 ms at 16 kHz, bytes


def load_key() -> None:
    env = Path(__file__).resolve().parents[1] / ".env"
    for line in env.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY=") and "GEMINI_API_KEY" not in os.environ:
            os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip().strip('"')


async def send_audio(ws: aiohttp.ClientWebSocketResponse, pcm: bytes) -> None:
    deadline = time.perf_counter()
    for offset in range(0, len(pcm), FRAME):
        chunk = pcm[offset : offset + FRAME].ljust(FRAME, b"\0")
        audio = {"data": base64.b64encode(chunk).decode(), "mimeType": "audio/pcm;rate=16000"}
        await ws.send_str(json.dumps({"realtimeInput": {"audio": audio}}))
        deadline += 0.02
        await asyncio.sleep(max(0.0, deadline - time.perf_counter()))


async def run(manual: bool, sentences: list[bytes], barge: bytes) -> tuple[list[float], str]:
    setup = gemini_live.setup_message(gemini_live.DEFAULT_MODEL, "Kore", with_work=False)
    if manual:
        setup["setup"]["realtimeInputConfig"] = {"automaticActivityDetection": {"disabled": True}}
    headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    times: list[float] = []
    state: dict[str, float | bool] = {"first": 0.0, "done": False, "interrupted": False}
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(gemini_live.URL, headers=headers, heartbeat=20) as ws,
    ):
        await ws.send_str(json.dumps(setup))
        reply = await ws.receive(timeout=15)
        assert "setupComplete" in str(reply.data), reply.data

        async def read() -> None:
            async for message in ws:
                data = json.loads(message.data)
                content = data.get("serverContent") or {}
                if content.get("interrupted"):
                    state["interrupted"] = True
                for part in content.get("modelTurn", {}).get("parts", []):
                    if "inlineData" in part and not state["first"]:
                        state["first"] = time.perf_counter()
                if content.get("turnComplete"):
                    state["done"] = True

        reader = asyncio.create_task(read())
        silence = bytes(FRAME * 10)
        for pcm in sentences:
            state.update(first=0.0, done=False)
            if manual:
                await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
            await send_audio(ws, pcm)
            end = time.perf_counter()
            if manual:
                await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
            for _ in range(400):  # keep a live microphone: silence until the reply is over
                if state["done"]:
                    break
                await send_audio(ws, silence[: FRAME * 5])
            if state["first"]:
                times.append((float(state["first"]) - end) * 1000)
                print(f"{'manual' if manual else 'auto  '} {times[-1]:.0f} ms", flush=True)
            await asyncio.sleep(0.5)
        # barge-in: a long answer, then speech over it
        state.update(first=0.0, done=False, interrupted=False)
        long_q = render("Yelda", "Bana İstanbul'un tarihini uzun uzun anlatır mısın?")
        if manual:
            await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
        await send_audio(ws, long_q)
        if manual:
            await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
        for _ in range(200):
            if state["first"]:
                break
            await send_audio(ws, silence[: FRAME * 5])
        await send_audio(ws, silence[: FRAME * 50])  # 1 s into the answer
        t0 = time.perf_counter()
        if manual:
            await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
        await send_audio(ws, barge)
        for _ in range(30):
            if state["interrupted"]:
                break
            await send_audio(ws, silence[: FRAME * 5])
        barge_note = (
            f"interrupted after {(time.perf_counter() - t0) * 1000:.0f} ms (upper bound)"
            if state["interrupted"]
            else "not interrupted"
        )
        reader.cancel()
    return times, barge_note


async def main_async(args: argparse.Namespace) -> None:
    load_key()
    sentences = [render("Yelda", text) for text in SENTENCES[: args.turns]]
    barge = render("Yelda", "Dur dur, bir saniye.")
    for manual in (False, True) * args.rounds:
        times, barge_note = await run(manual, sentences, barge)
        name = "manual" if manual else "auto"
        print(
            f"== {name}: p50 {statistics.median(times):.0f} ms, min {min(times):.0f}, "
            f"max {max(times):.0f} (n={len(times)}); barge-in {barge_note}; "
            f"load {os.getloadavg()[0]:.1f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=1)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
