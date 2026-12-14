"""Does an idle conversation still answer on time after another program took the memory?

    nice -n 19 .venv/bin/python -m cadence.local --port 18781 &
    .venv/bin/python local/probe_idle_pressure.py --port 18781 --hog cpu --gap 5

One connection stays open (the virtual microphone of bench_loop_e2e.py). After a warm turn another
process takes memory while nobody speaks: ``--hog cpu`` holds 5 GiB of incompressible bytes for
six seconds, ``--hog gpu`` loads a second copy of the language model and answers five questions
with it. ``--gap`` seconds later the user speaks again. Printed per turn: the time from the end of
the user's speech to the first packet of the reply.

macOS puts the idle model and voice away to make room for the other process. This shows how long
the next turn waits for them, so run it on a machine whose memory is as full as it usually is.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Callable

LINES = ["Türkiye'nin başkenti neresi?", "Bugün çok yoruldum.", "Sence hafta sonu ne yapsam?"]
CPU_HOG_GIB = 5.0
CPU_HOG_HOLD_S = 6.0
GPU_HOG_QUESTIONS = [
    "Merhaba",
    "Türkiye'nin başkenti neresi?",
    "Bugün çok yoruldum.",
    "Sence hafta sonu için güzel bir plan ne olabilir?",
    "Bana kısa bir masal anlatır mısın?",
]


def hog_cpu() -> None:
    """Hold memory that cannot be compressed, the way another program that needs room does."""
    import numpy as np

    rng = np.random.default_rng()
    blocks = [
        rng.integers(0, 255, size=256 * 2**20, dtype=np.uint8) for _ in range(int(CPU_HOG_GIB * 4))
    ]
    time.sleep(CPU_HOG_HOLD_S)
    del blocks


def hog_gpu() -> None:
    """Load a second copy of the language model and talk to it: memory the GPU has to find."""
    from mlx_lm import load, stream_generate
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    from cadence.local.mlx_brain import DEFAULT_REPO
    from cadence.locales.voice_tr import LOCAL_PERSONA

    model, tokenizer = load(DEFAULT_REPO)[:2]
    cache = make_prompt_cache(model)
    sampler = make_sampler(temp=0.5)
    history: list[dict[str, str]] = []
    for question in GPU_HOG_QUESTIONS:
        messages = [
            {"role": "system", "content": LOCAL_PERSONA},
            *history,
            {"role": "user", "content": question},
        ]
        ids = list(tokenizer.apply_chat_template(messages, add_generation_prompt=True))
        answer = "".join(
            piece.text
            for piece in stream_generate(
                model,
                tokenizer,
                ids[cache[0].offset :],
                max_tokens=100,
                sampler=sampler,
                prompt_cache=cache,
            )
        )
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer.strip()},
        ]


HOGS: dict[str, Callable[[], None]] = {"cpu": hog_cpu, "gpu": hog_gpu}


async def probe(port: int, voice: str, hog: str, gap_s: float) -> None:
    import aiohttp
    from bench_loop_e2e import Listener, play, render, silence

    async def turn(pcm: bytes) -> str:
        stamp: dict[str, float] = {}
        listener.speech_ended.clear()
        await play(ws, pcm, stamp)
        await silence(ws, 1.0)
        await listener.let_it_finish(ws, stamp["last"])
        _, reply_ms, _ = listener.since(stamp["last"])
        return "no reply" if reply_ms is None else f"first reply packet {reply_ms:.0f} ms"

    clips = [render(voice, line) for line in LINES]
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(f"http://127.0.0.1:{port}/ws", max_msg_size=1 << 22) as ws,
    ):
        await ws.receive()  # hello
        listener = Listener(ws)
        await asyncio.wait_for(listener.ready.wait(), 90)
        print("warm turn:     ", await turn(clips[0]), flush=True)
        other = await asyncio.create_subprocess_exec(sys.executable, __file__, "--as-hog", hog)
        started = time.perf_counter()
        leaving = asyncio.create_task(other.wait())
        while not leaving.done():
            await silence(ws, 0.5)  # the page's microphone keeps streaming
        if other.returncode != 0:
            raise SystemExit(f"the {hog} hog failed with exit code {other.returncode}")
        print(f"another process took memory for {time.perf_counter() - started:.0f} s", flush=True)
        await silence(ws, gap_s)
        print("after pressure:", await turn(clips[1]), flush=True)
        print("next turn:     ", await turn(clips[2]), flush=True)
    print(f"load {os.getloadavg()[0]:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--port", type=int, default=18781)
    parser.add_argument("--voice", default="Yelda")
    parser.add_argument("--hog", choices=sorted(HOGS), default="cpu")
    parser.add_argument("--gap", type=float, default=0.0, help="idle seconds after the pressure")
    parser.add_argument("--as-hog", choices=sorted(HOGS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.as_hog is not None:
        HOGS[args.as_hog]()
        return
    asyncio.run(probe(args.port, args.voice, args.hog, args.gap))


if __name__ == "__main__":
    main()
