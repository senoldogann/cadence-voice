"""What happens when the user starts to answer over the last words of a reply?

    nice -n 19 .venv/bin/python -m cadence.local --port 18781 &
    .venv/bin/python local/probe_closing_overlap.py --port 18781 --lead 0.4

People start to answer before the other has quite finished. Per round the virtual microphone of
bench_loop_e2e.py asks for something, waits until the whole reply has been sent, and starts its
next sentence ``--lead`` seconds before a speaker would finish playing that reply. Printed per
round: whether the server held the playback (``gate``) or dropped it (``stop``), how much of the
reply was still unplayed at that moment, and when the next reply came.

The microphone talks to the server directly: no room, no echo of the reply in it.
"""

from __future__ import annotations

import argparse
import asyncio
import time

import aiohttp
from bench_loop_e2e import Listener, play, render, silence

ROUNDS = [
    ("Sence hafta sonu için güzel bir plan ne olabilir?", "Tamam, peki yağmur yağarsa ne yapalım?"),
    ("Bugün işte çok yoruldum, ne yapsam iyi gelir?", "Anladım, başka bir önerin var mı?"),
    ("Sabahları erken kalkmak için ne önerirsin?", "Olur, peki akşam kaçta yatmalıyım?"),
    ("Misafir gelecek, ne ikram etsem sence?", "Güzel fikir, yanına ne içecek koyayım?"),
]


async def all_sent(listener: Listener, ws: aiohttp.ClientWebSocketResponse) -> bool:
    """Send silence until the server says the reply has been sent whole."""
    deadline = time.perf_counter() + 40
    while not listener.speech_ended.is_set():
        if time.perf_counter() > deadline:
            return False
        await silence(ws, 0.04)
    return True


async def main_async(args: argparse.Namespace) -> None:
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"http://127.0.0.1:{args.port}/ws", max_msg_size=1 << 22) as ws,
    ):
        await ws.receive()  # hello
        listener = Listener(ws)
        await asyncio.wait_for(listener.ready.wait(), 90)
        # Rendered before any timing: the first rendering of a line takes a second or two.
        spoken = [(render(args.voice, ask), render(args.voice, follow)) for ask, follow in ROUNDS]
        for index, (ask, follow) in enumerate(spoken * args.rounds):
            asked: dict[str, float] = {}
            listener.speech_ended.clear()
            await play(ws, ask, asked)
            if not await all_sent(listener, ws):
                print(f"{index + 1}: no reply within 40 s")
                continue
            ends_at = listener.playback_end(asked["last"])
            left_s = ends_at - time.perf_counter()
            if left_s < args.lead + 0.1:
                print(
                    f"{index + 1}: the reply had {left_s:.2f} s left when it was all sent: too short"
                )
                await silence(ws, max(0.0, left_s) + 1.0)
                continue
            await silence(ws, left_s - args.lead)
            held, stopped = len(listener.pauses), len(listener.stops)
            said: dict[str, float] = {}
            await play(ws, follow, said)
            await silence(ws, args.wait)
            await listener.let_it_finish(ws, said["last"])
            marks = sorted(listener.pauses[held:] + listener.stops[stopped:])
            unplayed_ms = max(0.0, ends_at - marks[0]) * 1000 if marks else 0.0
            _, answer, _ = listener.since(said["last"])
            audible = listener.audible_since(said["last"])
            print(
                f"{index + 1}: spoke {1000 * (ends_at - said['first']):.0f} ms before the reply's "
                f"end; held {len(listener.pauses) - held}, stopped {len(listener.stops) - stopped}, "
                f"{unplayed_ms:.0f} ms of the reply unplayed at that moment; next reply "
                f"{answer and round(answer)} ms, audible {audible and round(audible)} ms",
                flush=True,
            )
            await asyncio.sleep(args.gap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=18781)
    parser.add_argument("--voice", default="Yelda")
    parser.add_argument("--lead", type=float, default=0.4, help="seconds before the reply's end")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--wait", type=float, default=4.0, help="seconds of silence per turn")
    parser.add_argument("--gap", type=float, default=0.5)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
