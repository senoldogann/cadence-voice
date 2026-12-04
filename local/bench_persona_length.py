"""First-piece latency of the front model against the length of its prompt (persona, history).

    nice -n 19 .venv/bin/python local/bench_persona_length.py [model]

gemma3 uses sliding-window attention, so Ollama cannot reuse the prompt prefix and reads the
whole prompt on every turn: the time to the first word grows with every token of persona and
history. This prints where the time goes.
"""

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import SENTENCES

from cadence.local.brains import FRONT_PERSONA, OllamaBrain

SHORT = (
    "Sen Dot'sun, Türkçe sesli asistan. Samimi ol, 'sen' de. En fazla iki kısa cümle; tek "
    "kelimelik bir tepkiyle başla (Tabii, Bence, Evet). Emoji yok. Bilmediğini uydurma."
)
TINY = "Dot'sun, sesli asistan. Türkçe, samimi, en fazla iki kısa cümle. Emoji yok."


async def measure(model: str, persona: str, turns: int) -> tuple[float, float]:
    brain = OllamaBrain(model, persona=persona, history_turns=turns)
    await brain.warm_up()
    firsts = []
    for text in SENTENCES:
        t0 = time.perf_counter()
        async for _piece in brain.reply(text, []):
            firsts.append((time.perf_counter() - t0) * 1000)
            break
    await brain.aclose()
    return statistics.median(firsts), max(firsts)


async def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
    for name, persona in (("current", FRONT_PERSONA), ("short", SHORT), ("tiny", TINY)):
        for turns in (0, 1, 3):
            p50, worst = await measure(model, persona, turns)
            print(
                f"persona {name:8s} ({len(persona.split()):2d} words) history {turns}: "
                f"first piece p50 {p50:4.0f} ms, max {worst:4.0f}"
            )


asyncio.run(main())
