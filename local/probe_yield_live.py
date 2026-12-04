"""Live probe of yielding through the running voice server (make voice-gemini): a backchannel
under Dot's voice must pause and resume it (Google never hears it), a real interruption must
stop it and get an answer to the new words.

    .venv/bin/python local/probe_yield_live.py --rounds 3 [--port 8780]

The probe plays the page: it streams a `say` voice as the microphone in real time, "plays"
Dot's audio at real speed (pausing on the gate as the page does) and sends the page's playback
reports (busy, queuedMs). Per round: ask for a long answer; 3 s into it say "Evet."; 2 s later
"Dur bir saniye, aslında Ankara'yı soracaktım." Reports what the server sent back and when.
No echo, no room: the real-microphone test is the one that decides. Audio leaves this Mac.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import render

FRAME = 640  # 20 ms at 16 kHz


class FakePage:
    def __init__(self) -> None:
        self.received_ms = 0.0
        self.played_ms = 0.0
        self.paused = False
        self.events: list[tuple[float, str]] = []
        self.agent = ""

    def queued_ms(self) -> float:
        return max(0.0, self.received_ms - self.played_ms)

    def tick(self, ms: float) -> None:
        if not self.paused:
            self.played_ms = min(self.received_ms, self.played_ms + ms)

    def note(self, kind: str) -> None:
        self.events.append((time.perf_counter(), kind))


async def round_trip(
    port: int, question: bytes, backchannel: bytes, cut: bytes
) -> dict[str, object]:
    page = FakePage()
    mic: list[bytes] = []
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"ws://127.0.0.1:{port}/ws?voice=Kore") as ws,
    ):
        await ws.send_str(json.dumps({"type": "hello"}))

        async def read() -> None:
            async for message in ws:
                if message.type == aiohttp.WSMsgType.BINARY:
                    page.received_ms += len(message.data) / 48
                    continue
                data = json.loads(message.data)
                kind = data["type"]
                if kind == "gate" and data["open"] and page.queued_ms() > 0:
                    page.paused = True
                    page.note("pause")
                elif kind == "resume":
                    page.paused = False
                    page.note("resume")
                elif kind == "stop":
                    page.paused = False
                    page.received_ms = page.played_ms  # the rest is dropped
                    page.note("stop")
                elif kind == "caption" and data["who"] == "agent":
                    page.agent = data["text"]

        async def microphone() -> None:
            deadline = time.perf_counter()
            reports = 0
            while True:
                frame = mic.pop(0) if mic else bytes(FRAME)
                await ws.send_bytes(frame)
                page.tick(20)
                reports += 1
                if reports % 5 == 0:
                    report = {
                        "type": "played",
                        "id": 0,
                        "ms": page.played_ms,
                        "busy": page.queued_ms() > 0,
                        "queuedMs": page.queued_ms(),
                    }
                    await ws.send_str(json.dumps(report))
                deadline += 0.02
                await asyncio.sleep(max(0.0, deadline - time.perf_counter()))

        def speak(pcm: bytes) -> float:
            mic.extend(pcm[i : i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(pcm), FRAME))
            return time.perf_counter()

        tasks = [asyncio.create_task(read()), asyncio.create_task(microphone())]
        await asyncio.sleep(1.0)
        speak(question)
        while page.played_ms < 3000:  # noqa: ASYNC110 - polls the simulated speaker, 3 s in
            await asyncio.sleep(0.05)
        heard_before = page.agent
        bc_at = speak(backchannel)
        bc_ms = len(backchannel) / 32
        await asyncio.sleep(2.0)
        after_bc = [(round((t - bc_at) * 1000), k) for t, k in page.events if t >= bc_at]
        cut_at = speak(cut)
        cut_ms = len(cut) / 32
        answered_from = page.received_ms
        new_answer_at = None
        deadline = time.perf_counter() + 12
        while time.perf_counter() < deadline:
            await asyncio.sleep(0.05)
            stopped = any(k == "stop" for t, k in page.events if t >= cut_at)
            if stopped and page.received_ms > page.played_ms + 1 and new_answer_at is None:
                new_answer_at = time.perf_counter()
            if new_answer_at and time.perf_counter() - new_answer_at > 4:
                break
        _ = answered_from
        after_cut = [(round((t - cut_at) * 1000), k) for t, k in page.events if t >= cut_at]
        for task in tasks:
            task.cancel()
    return {
        "backchannel_ms": round(bc_ms),
        "after_backchannel": after_bc,
        "cut_ms": round(cut_ms),
        "after_cut": after_cut,
        "new_answer_after_cut_end_ms": (
            round((new_answer_at - cut_at) * 1000 - cut_ms) if new_answer_at else None
        ),
        "answer_before": heard_before[-100:],
        "answer_after": page.agent[:200],
    }


async def main_async(args: argparse.Namespace) -> None:
    question = render("Yelda", "Bana İstanbul'un tarihini uzun uzun anlatır mısın?")
    backchannel = render("Yelda", "Evet.")
    cut = render("Yelda", "Dur bir saniye, aslında Ankara'yı soracaktım.")
    for number in range(1, args.rounds + 1):
        result = await round_trip(args.port, question, backchannel, cut)
        print(f"== round {number}: {json.dumps(result, ensure_ascii=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=8780)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
