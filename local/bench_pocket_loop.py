"""Real Pocket TTS Turkish through the loop's wrapper: time to first audio chunk, warm.

HF_HUB_OFFLINE=1 nice -n 19 .venv/bin/python local/bench_pocket_loop.py [voice]
"""

import asyncio
import statistics
import sys
import time

from cadence.local.pocket import PocketTurkishTTS

SENTENCES = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]


async def main() -> None:
    tts = PocketTurkishTTS(sys.argv[1] if len(sys.argv) > 1 else "female_1")
    t0 = time.perf_counter()
    await tts.warm_up()
    print(f"load + first render: {time.perf_counter() - t0:.2f} s")
    firsts: list[float] = []
    for text in SENTENCES * 3:
        t = time.perf_counter()
        first = None
        total = 0
        async for chunk in tts.synthesize(text):
            if first is None:
                first = time.perf_counter() - t
            total += len(chunk)
        firsts.append(first or 0.0)
        print(
            f"{first * 1000:6.0f} ms first, {time.perf_counter() - t:.2f} s total, {total / 48000:.2f} s audio  {text[:30]}"
        )
    print(
        f"first chunk p50 {statistics.median(firsts) * 1000:.0f} ms, max {max(firsts) * 1000:.0f} ms"
    )
    await tts.aclose()


asyncio.run(main())
