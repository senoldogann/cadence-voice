"""Blind listening pack: the cloud Turkish voices on casual, disfluent lines (hmm, şey, laughs).

    nice -n 19 uv run python local/tts/bench_human_lines.py

The author's ear decides which voice sounds most like a person in a real conversation. Each voice
gets the same five spoken lines; nonverbal cues are written in each vendor's own tag syntax
(Cartesia ``[laughter]``, Inworld ``[laugh]`` ``[breathe]`` ``[sigh]``). Files are named by a
letter only, so the listening is blind; the key (letter to voice and first-audio times) is
written next to this script's output in ``key.md`` of the workspace results folder.
"""

from __future__ import annotations

import asyncio
import os
import statistics
import time
import wave
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import inference
from livekit.agents.utils import http_context

OUT = Path("voice-samples") / "01 INSAN GIBI - kor dinleme"
KEY = Path("local/tts/results/human_lines_key.md")

LINES = [
    "Hmm, valla bak şimdi... bence asıl mesele modellerin akıllanması değil, iş yapmaya başlaması.",
    "Yani şey, nasıl desem... dün akşamki maçı izledin mi? {laugh} Ben hâlâ inanamıyorum ya.",
    "Aa, dur dur, bir saniye. {breath} Haklısın, ben yanlış anladım, kusura bakma.",
    "Hı hı... evet... {sigh} anlıyorum, zor bir gün geçirmişsin.",
    "Tamam, hallettim. Yarın saat üçte toplantın var, ondan önce raporu bitirsen iyi olur.",
]
TAGS = {
    "cartesia": {"laugh": "[laughter]", "breath": "", "sigh": ""},
    "inworld": {"laugh": "[laugh]", "breath": "[breathe]", "sigh": "[sigh]"},
    "plain": {"laugh": "", "breath": "", "sigh": ""},
}
# (letter, label, model, voice or None, tag syntax). Leyla and Taylan are Cartesia's Turkish voices.
CANDIDATES = [
    ("A", "cartesia-sonic-3.6 default", "cartesia/sonic-3.6", None, "cartesia"),
    ("B", "inworld-tts-2 default", "inworld/inworld-tts-2", None, "inworld"),
    (
        "C",
        "cartesia-sonic-3.6 leyla",
        "cartesia/sonic-3.6",
        "fa7bfcdc-603c-4bf1-a600-a371400d2f8c",
        "cartesia",
    ),
    ("D", "inworld-tts-2-flash default", "inworld/inworld-tts-2-flash", None, "inworld"),
    (
        "E",
        "cartesia-sonic-3.6 taylan",
        "cartesia/sonic-3.6",
        "c1cfee3d-532d-47f8-8dd2-8e5b2b66bf1d",
        "cartesia",
    ),
    ("F", "xai-tts-1 default", "xai/tts-1", None, "plain"),
]


def spoken(line: str, syntax: str) -> str:
    return " ".join(line.format(**TAGS[syntax]).split())


async def render(tts: inference.TTS, text: str) -> tuple[float, list[bytes], int]:
    started = time.perf_counter()
    first_ms = -1.0
    chunks: list[bytes] = []
    rate = 24000
    async with tts.synthesize(text) as stream:
        async for event in stream:
            if first_ms < 0:
                first_ms = (time.perf_counter() - started) * 1000
            rate = event.frame.sample_rate
            chunks.append(bytes(event.frame.data))
    return first_ms, chunks, rate


def write_wav(path: Path, chunks: list[bytes], rate: int) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(chunks))


async def main() -> list[str]:
    load_dotenv(".env")
    OUT.mkdir(parents=True, exist_ok=True)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        f"load average {os.getloadavg()[0]:.1f}",
        "",
        "| letter | voice | first audio p50 ms | note |",
        "|---|---|---|---|",
    ]
    async with http_context.open():
        for letter, label, model, voice, syntax in CANDIDATES:
            options: dict[str, object] = {"model": model, "language": "tr"}
            if voice:
                options["voice"] = voice
            tts = inference.TTS(**options)
            try:
                await render(tts, "Merhaba")  # warm-up: connection set-up is not first-audio time
                results = [await render(tts, spoken(line, syntax)) for line in LINES]
            except Exception as error:
                note = f"failed: {type(error).__name__}: {str(error).splitlines()[0][:100]}"
                rows.append(f"| {letter} | {label} | - | {note} |")
                print(f"{letter} {label}: {note}")
                await tts.aclose()
                continue
            for index, (_, chunks, rate) in enumerate(results, start=1):
                write_wav(OUT / f"{letter}_{index}.wav", chunks, rate)
            p50 = statistics.median(r[0] for r in results)
            rows.append(f"| {letter} | {label} | {p50:.0f} | ok |")
            print(f"{letter} {label}: first audio p50 {p50:.0f} ms")
            await tts.aclose()
    return rows


if __name__ == "__main__":
    KEY.write_text("\n".join(asyncio.run(main())) + "\n", encoding="utf-8")
