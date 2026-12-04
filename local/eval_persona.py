"""Compare two Gemini Live personas on the same conversations, by what Dot actually says.

    .venv/bin/python local/eval_persona.py --base <git rev> [--reps 2] [--out FILE]

Each scenario is a short conversation of typed user turns sent to a fresh Gemini Live session
(the same model, voice and turn settings as the voice page; only the system instruction
differs). The spoken answer's own transcript is kept and scored with plain counts:

- ``filler_start``: share of answers that open with a filler or reaction word;
- ``markers_per_100w``: discourse markers per 100 words; ``repeat``: answers using one marker
  twice; ``in_serious``: markers in the scenarios where none belong (bad news, plain facts);
- ``ends_with_question``, ``formal``: "elbette", "memnuniyetle", "harika soru" and the like;
- ``words``: answer length.

The transcripts go to a JSON file, so a blind judge (a person or a model) can rate them too.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import subprocess
from pathlib import Path
from typing import Any

import aiohttp
from dotenv import load_dotenv

from cadence.local.gemini_live import URL, setup_message
from cadence.locales import voice_tr

#: (name, serious, user turns). ``serious``: a scenario where fillers do not belong.
SCENARIOS: list[tuple[str, bool, list[str]]] = [
    ("opinion_ai", False, ["Bu son zamanlarda AI dünyasında ne oldu ya, yorumun ne?"]),
    (
        "story",
        False,
        ["Dün akşam markete gittim, kasada sıra o kadar uzundu ki sonunda bıraktım çıktım."],
    ),
    ("bad_news", True, ["Babaannem dün hastaneye kaldırıldı, biraz kötüyüm."]),
    ("fact", True, ["Su kaç derecede kaynar?"]),
    ("surprise", False, ["İşten çıkıp Finlandiya'da kendi şirketimi kurmaya karar verdim."]),
    ("advice", False, ["Akşam yemeğinde ne yesem bilemedim, bir fikir ver."]),
    ("agree", False, ["Bence sabah erken kalkmak her şeyi değiştiriyor, değil mi?"]),
    ("disagree", False, ["Bence kahve sağlığa tamamen zararlı, hiç içmemek lazım."]),
    (
        "memory",
        False,
        [
            "Benim adım Deniz, Erzurum'da yaşıyorum.",
            "Hava çok soğuk burada.",
            "Az önce sana nerede yaşadığımı söylemiştim, hatırlıyor musun?",
        ],
    ),
    ("casual_abi", False, ["Abi ya bugün hiç halim yok, maç da kötü geçti."]),
    ("explain", False, ["Kısaca anlat, yapay zekâ modelleri nasıl öğreniyor?"]),
    ("small_talk", False, ["Naber, nasıl gidiyor?"]),
    # held out: written after the persona's examples, nothing like them in the prompt
    ("heldout_pet", True, ["Kedimiz bu sabah öldü, on dört yaşındaydı."]),
    ("heldout_win", False, ["Bugün ehliyet sınavını tek seferde geçtim!"]),
    ("heldout_plan", False, ["Hafta sonu kampa mı gitsek yoksa evde mi kalsak, kararsızım."]),
    ("heldout_tired", False, ["Üç gecedir doğru dürüst uyuyamadım, kafam hiç çalışmıyor."]),
]

MARKERS = [
    "hmm",
    "hımm",
    "aa",
    "haa",
    "yaa",
    "ah be",
    "hadi ya",
    "sahi mi",
    "bak şimdi",
    "valla",
    "vallahi",
    "yani",
    "şey",
    "işte",
    "hani",
    "he",
    "aynen",
    "tabii",
    "neyse",
    "ya",
    "vay",
    "ah",
]
FORMAL = [
    "elbette",
    "memnuniyetle",
    "harika soru",
    "güzel soru",
    "size ",
    "sizin ",
    "efendim",
    "yardımcı olabilirim",
    "yardımcı olmaktan",
]
TURN_TIMEOUT_S = 30
WORD = re.compile(r"[\wçğıöşüâîû]+", re.IGNORECASE)


def markers_in(text: str) -> list[str]:
    low = " " + " ".join(WORD.findall(text.lower())) + " "
    # "şey" after a determiner is the noun "thing" ("bir şey", "her şey"), not the filler
    for noun in ("bir şey", "hiçbir şey", "her şey", "o şey", "bu şey"):
        low = low.replace(f" {noun} ", " _ ")
    found = []
    for marker in sorted(MARKERS, key=len, reverse=True):  # "ah be" once, not also as "ah"
        count = low.count(f" {marker} ")
        found += [marker] * count
        low = low.replace(f" {marker} ", " _ ")
    return found


def opens_with_marker(text: str) -> bool:
    words = WORD.findall(text.lower())
    head = " ".join(words[:2])
    return any(head == m or head.startswith(m + " ") for m in MARKERS)


def persona_at(rev: str) -> str:
    source = subprocess.run(
        ["git", "show", f"{rev}:src/cadence/locales/voice_tr.py"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    scope: dict[str, Any] = {}
    exec(compile(source, "voice_tr@" + rev, "exec"), scope)  # our own file at an older commit
    return str(scope["LIVE_PERSONA"])


async def run_turns(http: aiohttp.ClientSession, persona: str, turns: list[str]) -> list[str]:
    setup = setup_message("gemini-4-live", None, with_work=False)
    setup["setup"]["systemInstruction"] = {"parts": [{"text": persona}]}
    answers: list[str] = []
    async with http.ws_connect(URL, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}) as ws:
        await ws.send_str(json.dumps(setup))
        await ws.receive()
        for turn in turns:
            await ws.send_str(json.dumps({"realtimeInput": {"text": turn}}))
            said: list[str] = []

            async def collect(said: list[str] = said) -> None:
                async for message in ws:
                    content = json.loads(message.data).get("serverContent", {})
                    if content.get("outputTranscription", {}).get("text"):
                        said.append(content["outputTranscription"]["text"])
                    if content.get("turnComplete"):
                        return

            try:
                await asyncio.wait_for(collect(), TURN_TIMEOUT_S)
            except TimeoutError:
                said.append(" [timeout]")
            answers.append("".join(said).strip())
    return answers


def score(rows: list[dict[str, Any]]) -> dict[str, float]:
    answers = [(r["serious"], a) for r in rows for a in r["answers"]]
    words = [len(WORD.findall(a)) for _, a in answers]
    marks = [markers_in(a) for _, a in answers]
    return {
        "answers": len(answers),
        "filler_start": sum(opens_with_marker(a) for _, a in answers) / len(answers),
        "markers_per_100w": 100 * sum(map(len, marks)) / max(1, sum(words)),
        "repeat": sum(any(m.count(x) > 1 for x in set(m)) for m in marks) / len(answers),
        "in_serious": sum(len(m) for (s, _), m in zip(answers, marks, strict=True) if s),
        "ends_with_question": sum(a.rstrip().endswith("?") for _, a in answers) / len(answers),
        "formal": sum(any(f in a.lower() for f in FORMAL) for _, a in answers),
        "words_median": statistics.median(words),
    }


async def main() -> tuple[str, dict[str, list[dict[str, Any]]]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="the git revision of the old persona")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--out", default="eval-persona.json")
    args = parser.parse_args()
    load_dotenv(".env")
    personas = {"base": persona_at(args.base), "new": voice_tr.LIVE_PERSONA}
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in personas}
    async with aiohttp.ClientSession() as http:
        for rep in range(args.reps):
            for name, serious, turns in SCENARIOS:
                for label, persona in personas.items():  # interleaved: same minute, same load
                    answers = await run_turns(http, persona, turns)
                    print(rep, name, label, len(" ".join(answers).split()), "words", flush=True)
                    results[label].append(
                        {
                            "scenario": name,
                            "rep": rep,
                            "serious": serious,
                            "turns": turns,
                            "answers": answers,
                        }
                    )
    return args.out, results


if __name__ == "__main__":
    out, results = asyncio.run(main())
    Path(out).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for label, rows in results.items():
        print(label, json.dumps({k: round(v, 3) for k, v in score(rows).items()}))
