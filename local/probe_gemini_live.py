"""Probe Gemini Live (speech to speech) in Turkish: first-audio time and a listening file.

    .venv/bin/python local/probe_gemini_live.py [--model gemini-4-live] [--voice NAME]

Free tier key in ``.env`` (``GEMINI_API_KEY``). Sends a few spoken-style Turkish lines as text
turns, records the audio answer of each to the listening folder and prints the time from the end
of the turn to the first audio byte, with the model's own transcript of what it said.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import time
import wave
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

from cadence.locales.voice_tr import LIVE_PERSONA

URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
OUT = Path("voice-samples") / "02 GEMINI LIVE"
LINES = [
    "Merhaba, nasılsın?",
    "Bu son zamanlarda ne oldu ya bu yapay zekâ dünyasında, ne diyorsun, yorumun ne?",
    "Bana kısa bir hikâye anlat, sen seç.",
    "Bugün çok yoruldum valla.",
]
PERSONA = LIVE_PERSONA


async def turn(ws: aiohttp.ClientWebSocketResponse, text: str) -> tuple[float, bytes, str]:
    await ws.send_str(json.dumps({"realtimeInput": {"text": text}}))
    sent = time.perf_counter()
    first = -1.0
    audio = bytearray()
    said: list[str] = []
    async for message in ws:
        data = json.loads(message.data)
        content = data.get("serverContent", {})
        for part in content.get("modelTurn", {}).get("parts", []):
            inline = part.get("inlineData")
            if inline and inline.get("mimeType", "").startswith("audio/pcm"):
                if first < 0:
                    first = (time.perf_counter() - sent) * 1000
                audio += base64.b64decode(inline["data"])
        transcript = content.get("outputTranscription", {}).get("text")
        if transcript:
            said.append(transcript)
        if content.get("turnComplete"):
            break
    return first, bytes(audio), "".join(said)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-4-live")
    parser.add_argument("--voice", default=None)
    args = parser.parse_args()
    load_dotenv(".env")
    OUT.mkdir(parents=True, exist_ok=True)
    setup: dict[str, object] = {
        "model": f"models/{args.model}",
        "generationConfig": {"responseModalities": ["AUDIO"]},
        "systemInstruction": {"parts": [{"text": PERSONA}]},
        "outputAudioTranscription": {},
    }
    if args.voice:
        setup["generationConfig"] = {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": args.voice}}},
        }
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(URL, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}) as ws,
    ):
        await ws.send_str(json.dumps({"setup": setup}))
        reply = await ws.receive()
        print("setup:", str(reply.data)[:160])
        for index, line in enumerate(LINES, start=1):
            first, audio, said = await turn(ws, line)
            name = (
                f"{args.model}_{args.voice or 'default'}_ilk-ses-{round(first)}ms_{index:02d}.wav"
            )
            with wave.open(str(OUT / name), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(24000)
                out.writeframes(audio)
            print(f"{index}: first audio {first:.0f} ms, {len(audio) / 48000:.1f} s | {said}")


if __name__ == "__main__":
    asyncio.run(main())
