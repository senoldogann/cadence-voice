"""Time to first token and to first speakable clause of a local ollama model, warm.

nice -n 19 .venv/bin/python local/bench_llm_ttft.py gemma3:4b [runs]
"""

import json
import sys
import time
import urllib.request

SYSTEM = (
    "Sen Dot'sun, Türkçe konuşan sesli bir asistansın. Kısa, doğal, samimi cevap ver: en fazla "
    "iki cümle. Önce kısa bir cümle ile başla."
)
PROMPTS = [
    "Bugün hava nasıl olur sence, dışarı çıkmalı mıyım?",
    "Bana kısaca bir toplantı özeti nasıl yazılır anlatır mısın?",
    "Şu an biraz yorgunum ama işi bitirmem lazım, ne yapayım?",
]


def one(model: str, prompt: str) -> tuple[float, float, str]:
    body = {
        "model": model,
        "stream": True,
        "keep_alive": "10m",
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "options": {"num_predict": 60, "temperature": 0.6},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = clause = None
    text = ""
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            piece = json.loads(line).get("message", {}).get("content", "")
            if piece and first is None:
                first = time.perf_counter() - t0
            text += piece
            if clause is None and len(text.split()) >= 3 and any(c in text for c in ",.!?:"):
                clause = time.perf_counter() - t0
    return (first or 0) * 1000, (clause or 0) * 1000, text


model = sys.argv[1]
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
one(model, "Merhaba")  # load into memory: not timed
firsts, clauses = [], []
for _i in range(runs):
    for prompt in PROMPTS:
        f, c, text = one(model, prompt)
        firsts.append(f)
        clauses.append(c)
        print(f"{f:6.0f} ms first token, {c:6.0f} ms first clause | {text[:70]!r}")
firsts.sort()
clauses.sort()
print(
    f"{model}: first token p50 {firsts[len(firsts) // 2]:.0f} ms, "
    f"first clause p50 {clauses[len(clauses) // 2]:.0f} ms (n={len(firsts)})"
)
