"""Same dialogue, several front models: what they say and when the first piece comes.

    nice -n 19 .venv/bin/python local/bench_brain_quality.py mlx openai/gpt-4.1-mini ...

`mlx` is the local gemma3 4B; anything else is a LiveKit Inference model (cloud, needs .env).
The user lines are real speech-to-text output, mistakes included.
"""

import asyncio
import sys
import time

from dotenv import load_dotenv

DIALOGUE = [
    "Merhaba nasılsın",
    "Bu son zamanlarda ne oldu ya bu AI dünyasında ne diyorsun Yorumun ne Yani Ne diyorsun bu nasıl olacak",
    "Bana biraz Türkçe tekerleme okur musun",
    "Biz balığın her türlü üstünü tuttuk aslanım",
    "Vallahi işte genelde yani böyle büyük balık Mayı severiz en azından yani Biliyorsun ya hani bu Büyük kapaklar vs",
    "Ne anladın sen bu konuşmadan favorim neymiş",
    "Bugün biraz yorgunum açıkçası işten geldim",
]


async def run(name: str) -> None:
    if name == "mlx":
        from cadence.local.mlx_brain import MlxBrain, MlxEngine
        from cadence.locales.voice_tr import LOCAL

        brain = MlxBrain(MlxEngine(), copy=LOCAL)
    else:
        from cadence.local.cloud_brain import LiveKitBrain

        brain = LiveKitBrain(name)
    await brain.warm_up()
    print(f"\n=== {name}")
    firsts = []
    for text in DIALOGUE:
        t0 = time.perf_counter()
        pieces, first = [], None
        async for piece in brain.reply(text, []):
            first = first or (time.perf_counter() - t0) * 1000
            pieces.append(piece)
        firsts.append(first or 0)
        print(f"K: {text}\nD: {' | '.join(pieces)}   [{first:.0f} ms]")
    ordered = sorted(firsts)
    print(f"first piece p50 {ordered[len(ordered) // 2]:.0f} ms, max {ordered[-1]:.0f}")
    await brain.aclose()


async def main() -> None:
    load_dotenv(".env")
    for name in sys.argv[1:]:
        await run(name)


asyncio.run(main())
