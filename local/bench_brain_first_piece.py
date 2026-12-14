"""Time to the first speakable piece of the real OllamaBrain (persona, splitter, history), warm.

nice -n 19 .venv/bin/python local/bench_brain_first_piece.py [model] [rounds]
"""

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import SENTENCES

from cadence.local.brains import OllamaBrain
from cadence.local.mlx_brain import MlxBrain, MlxEngine
from cadence.locales.voice_tr import LOCAL


async def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    brain = MlxBrain(MlxEngine(), copy=LOCAL) if model == "mlx" else OllamaBrain(model)
    await brain.warm_up()
    firsts: list[float] = []
    for _ in range(rounds):
        for text in SENTENCES:
            t0 = time.perf_counter()
            pieces: list[str] = []
            first = None
            async for piece in brain.reply(text, []):
                if first is None:
                    first = (time.perf_counter() - t0) * 1000
                pieces.append(piece)
            firsts.append(first or 0)
            print(f"{first:5.0f} ms  {pieces[0]!r}  (+{len(pieces) - 1} pieces)")
    print(
        f"{model}: first piece p50 {statistics.median(firsts):.0f} ms, max {max(firsts):.0f} (n={len(firsts)})"
    )
    await brain.aclose()


asyncio.run(main())
