"""Record Dot's listening sounds ("hmm", "hı") in the Gemini Live voice itself.

    .venv/bin/python local/make_ack_clips.py [--voice NAME]

Gemini Live answers about 0.95 s after the user stops, whatever the settings (measured
2026-12-03: silence 150/200/300 ms and thinking default/low all land at p50 950 to 1100 ms). A
person makes a small sound within a quarter second. The page plays one of these clips when the
user stops and Gemini is still silent, so they must be the same voice, short and soft. Writes
24 kHz mono s16le files to ``src/cadence/local/static/acks/`` and the index the page reads.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
OUT = Path(__file__).resolve().parent.parent / "src" / "cadence" / "local" / "static" / "acks"
#: Two kinds, after the Spoken Turkish Corpus counts (Aytaç-Demirçivi & Işık-Güler 2023: hıı
#: 16.9 %, hı-hı 13.9 %, hı 13.6 %, haa 10.3 %, hmm 8.7 % of 2,231 listener tokens): a
#: *continuer* (hı, hı hı, hıı, haa: "go on, I follow") after the user tells something, and a
#: *think* sound (hmm, hımm) after a question, where a person starts working on the answer.
SOUNDS = [
    ("continue", "Hı hı."),
    ("continue", "Hı."),
    ("continue", "Hıı."),
    ("continue", "Haa."),
    ("think", "Hmm."),
    ("think", "Hımm."),
]
INSTRUCTION = (
    "You are a voice actor recording short Turkish listening sounds for a conversation. Say "
    "exactly the sound you are given, once, softly and naturally, the way a friend reacts while "
    "listening. Nothing else: no other words, no greeting, no explanation."
)
MAX_SECONDS = 0.8


def trim(pcm: bytes, threshold: int = 600) -> bytes:
    samples = memoryview(pcm).cast("h")
    loud = [i for i, v in enumerate(samples) if abs(v) > threshold]
    if not loud:
        return b""
    start = max(0, loud[0] - 240)  # keep 10 ms of breath before the sound
    end = min(len(samples), loud[-1] + 1200)  # and 50 ms after it, for a natural tail
    return pcm[start * 2 : end * 2]


async def record(ws: aiohttp.ClientWebSocketResponse, text: str) -> tuple[bytes, str]:
    await ws.send_str(json.dumps({"realtimeInput": {"text": text}}))
    audio = bytearray()
    said: list[str] = []
    async for message in ws:
        content = json.loads(message.data).get("serverContent", {})
        for part in content.get("modelTurn", {}).get("parts", []):
            inline = part.get("inlineData")
            if inline and inline.get("mimeType", "").startswith("audio/pcm"):
                audio += base64.b64decode(inline["data"])
        if content.get("outputTranscription", {}).get("text"):
            said.append(content["outputTranscription"]["text"])
        if content.get("turnComplete"):
            break
    return trim(bytes(audio)), "".join(said).strip()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-4-live")
    parser.add_argument("--voice", default=None)
    parser.add_argument("--takes", type=int, default=2)
    args = parser.parse_args()
    load_dotenv(".env")
    out = OUT / (args.voice or "default")  # the page plays the folder of the voice that answers
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("ack-*.pcm"):
        old.unlink()
    generation: dict[str, object] = {"responseModalities": ["AUDIO"]}
    if args.voice:
        generation["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": args.voice}}
        }
    setup = {
        "model": f"models/{args.model}",
        "generationConfig": generation,
        "systemInstruction": {"parts": [{"text": INSTRUCTION}]},
        "outputAudioTranscription": {},
    }
    kept: list[dict[str, str]] = []
    async with aiohttp.ClientSession() as http:
        for take in range(args.takes):
            for index, (kind, sound) in enumerate(SOUNDS):
                # a fresh session per sound: within one session the model drifts into the
                # sounds it said before
                async with http.ws_connect(
                    URL, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
                ) as ws:
                    await ws.send_str(json.dumps({"setup": setup}))
                    await ws.receive()
                    pcm, said = await record(ws, sound)
                    seconds = len(pcm) / 48000
                    # the model drifts within a session ("Haa." came back as "Hımm."): a clip
                    # is kept only when its own transcript is the sound that was asked for
                    same = said.strip(" .").lower() == sound.strip(" .").lower()
                    ok = same and 0.12 < seconds <= MAX_SECONDS
                    print(f"{sound!r} take {take}: {seconds:.2f} s, said {said!r}, kept {ok}")
                    if ok:
                        name = f"ack-{index}-{take}.pcm"
                        (out / name).write_bytes(pcm)
                        kept.append({"file": name, "kind": kind, "sound": sound})
    (out / "index.json").write_text(json.dumps(kept, ensure_ascii=False))
    print(f"{len(kept)} clips in {out}")


if __name__ == "__main__":
    asyncio.run(main())
