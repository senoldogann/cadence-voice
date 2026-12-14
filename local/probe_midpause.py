"""Does the voice jump in when the user pauses mid-sentence? (virtual microphone)

Two ways to run it:

    # against a voice server that is already running (local/ab_turn_end.sh does this), any pause
    nice -n 19 .venv/bin/python -m cadence.local --gemini --port 18782 &
    nice -n 19 .venv/bin/python local/probe_midpause.py --port 18782 --pause 450

    # as cadence-bench scenes, Cadence on and off (starts its own servers), 600 or 1000 ms only
    nice -n 19 .venv/bin/python local/probe_midpause.py [--pause 600|1000] [--rounds 3]

With ``--port`` (or ``--url``) it is the one-off probe behind the 2026-12-03/04 numbers in
docs/LOCAL_VOICE.md: four Turkish sentences, each with two pauses of ``--pause`` ms (macOS ``say``
``[[slnc]]``), one session, and the last line ``--- pause N ms: cut in on k of 4 sentences``.
Lines are now rendered by cadence-bench's ``speech()`` (trimmed and levelled), where that probe
had its own trim. Without either it runs the ``<lang>-midpause-<pause>`` scenes of cadence-bench.
In both, a cut-in is agent audio arriving before the sentence's last frame went out.
The running-server probe also reports the subset inside a speech phase, so a listening sound
alone can be distinguished from an early answer.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

SENTENCES = [
    "Bugün şey [[slnc {p}]] markete gittim ve [[slnc {p}]] süt almayı unuttum.",
    "Aslında ben [[slnc {p}]] yarın için bir plan yapıyordum ama [[slnc {p}]] emin değilim.",
    "Hani geçen hafta [[slnc {p}]] konuştuğumuz o film vardı ya, [[slnc {p}]] onu izledim.",
    "Şimdi bak [[slnc {p}]] şöyle bir fikrim var, [[slnc {p}]] belki saçma gelecek.",
]
BENCH_PAUSES = (600, 1000)


async def probe_running(url: str, voice: str, pause: int) -> int:
    """Play the sentences into the server at ``url``; returns how many were cut into."""
    import aiohttp
    from bench_loop_e2e import Listener, play, render, silence

    clips = [render(voice, s.format(p=pause)) for s in SENTENCES]
    cut_ins = 0
    early_replies = 0
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"{url}/ws", max_msg_size=1 << 22) as ws,
    ):
        await ws.receive()  # hello
        listener = Listener(ws)
        await asyncio.sleep(1.0)
        for index, pcm in enumerate(clips):
            stamp: dict[str, float] = {}
            await play(ws, pcm, stamp)
            phases = [
                speech for t, speech, _ in listener.audio if stamp["first"] <= t < stamp["last"]
            ]
            cut_ins += bool(phases)
            early_replies += any(phases)
            outcome = "waited"
            if phases:
                outcome = "CUT IN (reply)" if any(phases) else "CUT IN (clip only)"
            print(f"{index + 1} {outcome}", flush=True)
            await silence(ws, 4.0)
            await listener.let_it_finish(ws, stamp["last"])
            await asyncio.sleep(0.5)
    print(f"Early replies on {early_replies} of {len(clips)} sentences", flush=True)
    print(f"--- pause {pause} ms: cut in on {cut_ins} of {len(clips)} sentences", flush=True)
    return cut_ins


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--port", type=int, help="probe the voice server on 127.0.0.1:PORT")
    target.add_argument("--url", help="probe the voice server at this URL (http://host:port)")
    parser.add_argument(
        "--pause",
        type=int,
        default=None,
        help="pause in ms: any value with --port/--url (default 450), "
        "600 or 1000 for the bench scenes (default 1000)",
    )
    parser.add_argument("--voice", default="Yelda", help="macOS voice (--port/--url only)")
    parser.add_argument("--lang", default="tr", help="bench scenes only")
    parser.add_argument("--rounds", type=int, default=3, help="bench scenes only")
    args = parser.parse_args(argv)
    if args.port is not None or args.url:
        url = (args.url or f"http://127.0.0.1:{args.port}").rstrip("/")
        pause = 450 if args.pause is None else args.pause
        if pause <= 0:
            parser.error("--pause must be above 0")
        asyncio.run(probe_running(url, args.voice, pause))
        return 0
    pause = 1000 if args.pause is None else args.pause
    if pause not in BENCH_PAUSES:
        parser.error(f"the bench scenes have pauses of 600 and 1000 ms; for {pause} use --port")
    from cadence.bench.cli import main as bench

    return bench(["--only", f"{args.lang}-midpause-{pause}", "--reps", str(args.rounds)])


if __name__ == "__main__":
    sys.exit(main())
