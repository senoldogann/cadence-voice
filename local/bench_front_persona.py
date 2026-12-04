"""The front model on chat prompts, and the router on both kinds: speed and routing.

    nice -n 19 .venv/bin/python local/bench_front_persona.py [model]

Prints the time to the first speakable piece of the real OllamaBrain, and how many of the chat
and task prompts the (pure) router sends where it should.
"""

import asyncio
import statistics
import sys
import time

from cadence.local.brains import OllamaBrain
from cadence.local.routing import needs_dot

CHAT = [
    "Merhaba, bugün nasılsın?",
    "Bugün işte çok yoruldum, canım hiçbir şey yapmak istemiyor.",
    "Türkiye'nin başkenti neresidir, biliyor musun?",
    "Kahve mi çay mı içmeliyim şu an, karar veremedim.",
    "Çocukken en sevdiğin oyun neydi, hiç düşündün mü?",
    "Bir toplantıya hazırlanıyorum ama biraz gerginim.",
    "Sence hafta sonu için güzel bir plan ne olabilir?",
    "Teşekkürler, çok yardımcı oldun.",
]
TASK = [
    "Yarınki toplantılarımı takvimden bakar mısın?",
    "Ahmet'e bir e-posta yaz, toplantıyı ertelediğimi söyle.",
    "Masaüstündeki rapor dosyasını aç.",
    "Bugün Helsinki'de hava kaç derece, internetten bak.",
    "Bana yarın sabah dokuzda hatırlat, diş doktoruna gideceğim.",
    "Son gelen e-postalarımı özetle.",
    "Şu GitHub deposundaki testleri çalıştır.",
    "Spotify'ı aç ve sakin bir şeyler çal.",
]


async def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
    brain = OllamaBrain(model)
    await brain.warm_up()
    firsts: list[float] = []
    for text in CHAT:
        brain._history.clear()  # every prompt is judged on its own
        t0 = time.perf_counter()
        pieces: list[str] = []
        first = None
        async for piece in brain.reply(text, []):
            first = first or (time.perf_counter() - t0) * 1000
            pieces.append(piece)
        firsts.append(first or 0)
        print(f"{first:4.0f} ms  {' | '.join(pieces)[:100]}")
    wrong = [t for t in CHAT if needs_dot(t)] + [t for t in TASK if not needs_dot(t)]
    print(
        f"{model}: first piece p50 {statistics.median(firsts):.0f} ms, max {max(firsts):.0f}; "
        f"router wrong on {len(wrong)} of {len(CHAT) + len(TASK)}"
    )
    await brain.aclose()


asyncio.run(main())
