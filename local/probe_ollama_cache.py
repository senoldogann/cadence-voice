"""Does Ollama reuse the prompt prefix? TTFT of a long fixed prefix with a varying last message.

nice -n 19 .venv/bin/python local/probe_ollama_cache.py [model]
"""

import json
import sys
import time
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b"
SYSTEM = "Sen Dot'sun, Türkçe sesli asistan. Kısa konuş. " + "Samimi ve doğal ol. " * 40
HISTORY = []
for i in range(6):
    HISTORY += [
        {
            "role": "user",
            "content": f"Bu {i}. soru: bugün neler yaptın, bana kısaca anlatır mısın?",
        },
        {"role": "assistant", "content": "Tabii, bugün biraz çalıştım ve sonra dinlendim."},
    ]
LAST = [
    "Bugün çok yoruldum.",
    "Yarın ne yapsam?",
    "Bir çay içsem mi?",
    "Hafta sonu planın var mı?",
    "Biraz sıkıldım.",
    "Müzik açsak mı?",
]


def ttft(extra: dict, last: str) -> float:
    body = {
        "model": MODEL,
        "stream": True,
        "keep_alive": "10m",
        "messages": [
            {"role": "system", "content": SYSTEM},
            *HISTORY,
            {"role": "user", "content": last},
        ],
        "options": {"num_predict": 4, "temperature": 0.6, **extra},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if json.loads(line).get("message", {}).get("content"):
                return (time.perf_counter() - t0) * 1000
    return -1


for label, extra in (
    ("default ctx", {}),
    ("num_ctx 2048", {"num_ctx": 2048}),
    ("num_ctx 1024", {"num_ctx": 1024}),
):
    ttft(extra, "ısınma")
    values = [ttft(extra, text) for text in LAST]
    print(
        f"{label:14s} ttft ms: {[round(v) for v in values]}  median {sorted(values)[len(values) // 2]:.0f}"
    )
