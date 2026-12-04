"""Does the voice jump in when the user pauses mid-sentence? (virtual microphone)

    nice -n 19 .venv/bin/python -m cadence.local --gemini --port 18782 &
    nice -n 19 .venv/bin/python local/probe_midpause.py --port 18782

Each sentence carries natural pauses of ``--pause`` ms (macOS ``say`` ``[[slnc]]``). A cut-in is
any reply audio that arrives before the last frame of the sentence went out.
"""

from __future__ import annotations

import argparse
import asyncio

import aiohttp
from bench_loop_e2e import Listener, play, render, silence

SENTENCES = [
    "Bugün şey [[slnc {p}]] markete gittim ve [[slnc {p}]] süt almayı unuttum.",
    "Aslında ben [[slnc {p}]] yarın için bir plan yapıyordum ama [[slnc {p}]] emin değilim.",
    "Hani geçen hafta [[slnc {p}]] konuştuğumuz o film vardı ya, [[slnc {p}]] onu izledim.",
    "Şimdi bak [[slnc {p}]] şöyle bir fikrim var, [[slnc {p}]] belki saçma gelecek.",
]


async def main_async(args: argparse.Namespace) -> None:
    clips = [render(args.voice, s.format(p=args.pause)) for s in SENTENCES]
    cut_ins = 0
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"http://127.0.0.1:{args.port}/ws", max_msg_size=1 << 22) as ws,
    ):
        await ws.receive()  # hello
        listener = Listener(ws)
        await asyncio.sleep(1.0)
        for index, pcm in enumerate(clips):
            stamp: dict[str, float] = {}
            await play(ws, pcm, stamp)
            early = [t for t, _, _ in listener.audio if stamp["first"] <= t < stamp["last"]]
            cut_ins += bool(early)
            print(f"{index + 1} {'CUT IN' if early else 'waited'}", flush=True)
            await silence(ws, 4.0)
            await listener.let_it_finish(ws, stamp["last"])
            await asyncio.sleep(0.5)
    print(f"--- pause {args.pause} ms: cut in on {cut_ins} of {len(clips)} sentences")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=18782)
    parser.add_argument("--voice", default="Yelda")
    parser.add_argument("--pause", type=int, default=450)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
