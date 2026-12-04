"""Cloud Turkish TTS as a quality bar for the local voices (never the default path).

    uv run python local/tts/bench_cloud_reference.py

Uses LiveKit Inference with the project key from .env (no vendor account of its own): Cartesia
Sonic, Inworld TTS 2 and xAI TTS. For each voice it renders the five test sentences, writes the
WAVs to the listening folder with the first-audio time in the file name, and prints a table.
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

OUT = Path("voice-samples")
SENTENCES = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Hmm, bunu duyduğuma çok üzüldüm, umarım yakında daha iyi olur.",
    "Siparişin kargoya verildi, on iki aralıkta elinde olur.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]
# (label, model, voice or None for the gateway's default). Leyla and Taylan are the Turkish voices
# Cartesia names on its Turkish page; the ids come from a third-party list and may be refused.
CANDIDATES = [
    ("cartesia-sonic-3_varsayilan", "cartesia/sonic-3", None),
    ("cartesia-sonic-3_leyla", "cartesia/sonic-3", "fa7bfcdc-603c-4bf1-a600-a371400d2f8c"),
    ("cartesia-sonic-3_taylan", "cartesia/sonic-3", "c1cfee3d-532d-47f8-8dd2-8e5b2b66bf1d"),
    ("cartesia-sonic-3.6_varsayilan", "cartesia/sonic-3.6", None),
    ("inworld-tts-2_varsayilan", "inworld/inworld-tts-2", None),
    ("inworld-tts-2-flash_varsayilan", "inworld/inworld-tts-2-flash", None),
    ("xai-tts-1_varsayilan", "xai/tts-1", None),
]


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


async def main() -> None:
    load_dotenv(".env")
    os.makedirs(OUT, exist_ok=True)
    print(f"load average {os.getloadavg()[0]:.1f}")
    async with http_context.open():
        for label, model, voice in CANDIDATES:
            options: dict[str, object] = {"model": model, "language": "tr"}
            if voice:
                options["voice"] = voice
            tts = inference.TTS(**options)
            try:
                await render(tts, "Merhaba")  # warm-up: connection set-up is not first-audio time
                results = [await render(tts, text) for text in SENTENCES]
            except Exception as error:
                print(
                    f"{label}: failed: {type(error).__name__}: {str(error).splitlines()[0][:120]}"
                )
                await tts.aclose()
                continue
            firsts = [r[0] for r in results]
            for index, (first, chunks, rate) in enumerate(results, start=1):
                write_wav(OUT / f"{label}_ilk-ses-{round(first)}ms_{index:02d}.wav", chunks, rate)
            print(
                f"{label}: first audio median {statistics.median(firsts):.0f} ms "
                f"(short {firsts[0]:.0f}, long {firsts[4]:.0f}), streams yes"
            )
            await tts.aclose()


if __name__ == "__main__":
    asyncio.run(main())
