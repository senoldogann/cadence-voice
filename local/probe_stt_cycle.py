"""How the Apple dictation helper answers a cycle: audio, ``end_utterance``, transcripts, timings.

nice -n 19 .venv/bin/python local/probe_stt_cycle.py
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import FRAME, SENTENCES, render

from cadence.local.apple import AppleSpeechToText


async def main() -> None:
    stt = AppleSpeechToText()
    await stt.start()
    t0 = time.perf_counter()

    async def show() -> None:
        async for transcript in stt.transcripts():
            print(
                f"  {(time.perf_counter() - t0) * 1000:7.0f} ms {transcript.kind:8s} {transcript.text!r}"
            )

    reader = asyncio.create_task(show())
    for text in SENTENCES[:3]:
        pcm = render("Yelda", text)
        print("utterance:", text, f"({len(pcm) / 32000:.1f} s)")
        t0 = time.perf_counter()
        deadline = t0
        for offset in range(0, len(pcm), FRAME * 2):
            await stt.feed(pcm[offset : offset + FRAME * 2].ljust(FRAME * 2, b"\0"))
            deadline += 0.02
            await asyncio.sleep(max(0.0, deadline - time.perf_counter()))
        end = (time.perf_counter() - t0) * 1000
        print(f"  {end:7.0f} ms audio fed; calling end_utterance after 160 ms of quiet")
        await asyncio.sleep(0.16)  # the detector's pause
        await stt.end_utterance()
        await asyncio.sleep(1.0)
    reader.cancel()
    await stt.aclose()


asyncio.run(main())
