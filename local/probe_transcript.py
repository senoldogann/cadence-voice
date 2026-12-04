"""What does Gemini Live's input transcription give for a line that opens by calling someone?

    nice -n 19 .venv/bin/python local/probe_transcript.py [--lang tr|en|both]

The bridge's name-call drop (``Listening.calls_someone_else``) reads the user's line as Google
transcribed it: a capitalised word and a comma after it are the signal. This probe plays lines
through a real Live session with the manual turns the bridge uses (activityStart, the user's
audio, activityEnd) and prints the transcription pieces as they came, so you can see whether the
capital and the comma survive, and what the locale's rule says about the whole line.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import render
from probe_manual_turn import FRAME, load_key, send_audio

from cadence.local import gemini_live
from cadence.locales import voice_en, voice_tr

LINES = {
    "tr": (
        "Yelda",
        voice_tr.LISTENING,
        [
            "Oğlum, ayakkabılarını giy, okula geç kalıyoruz.",
            "Emir, gel bak, sen de makarna ister misin?",
            "Zeynep, gel yemek hazır.",
            "Mehmet, telefonu bana verir misin?",
            "Dot, bana kısa bir fıkra anlatır mısın?",
            "Abi, yarın hava nasıl?",
            "Tamam, bir fıkra anlat.",
            "Dur dur, bir saniye, aslında Ankara'yı soracaktım.",
        ],
    ),
    "en": (
        "Samantha",
        voice_en.LISTENING,
        [
            "Sam, put your shoes on, we're late for school.",
            "Emma, come here, do you want some pasta too?",
            "Look, I have this idea, and it may sound silly.",
            "Wait, wait, hold on, I actually meant Paris.",
            "Hey, what's the weather like tomorrow?",
        ],
    ),
}
WAIT_S = 4.0


async def transcribe(lines: list[bytes]) -> list[list[str]]:
    setup = gemini_live.setup_message(
        gemini_live.DEFAULT_MODEL, "Kore", with_work=False, own_turns=True
    )
    headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    pieces: list[str] = []
    out: list[list[str]] = []
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(gemini_live.URL, headers=headers, heartbeat=20) as ws,
    ):
        await ws.send_str(json.dumps(setup))
        reply = await ws.receive(timeout=15)
        assert "setupComplete" in str(reply.data), reply.data

        async def read() -> None:
            async for message in ws:
                if message.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    break
                content = json.loads(message.data).get("serverContent") or {}
                text = content.get("inputTranscription", {}).get("text")
                if text:
                    pieces.append(text)

        reader = asyncio.create_task(read())
        for pcm in lines:
            pieces.clear()
            await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
            await send_audio(ws, pcm)
            await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
            for _ in range(int(WAIT_S / 0.1)):
                await send_audio(ws, bytes(FRAME * 5))
            out.append(list(pieces))
        reader.cancel()
    return out


async def main_async(langs: list[str]) -> None:
    if "GEMINI_API_KEY" not in os.environ:
        load_key()
    for lang in langs:
        voice, rules, texts = LINES[lang]
        heard = await transcribe([render(voice, text) for text in texts])
        for text, got in zip(texts, heard, strict=True):
            line = "".join(got)
            print(
                f"{lang} «{text}»\n   pieces={got!r}\n   calls_someone_else="
                f"{rules.calls_someone_else(line)}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=("tr", "en", "both"), default="both")
    lang = parser.parse_args().lang
    asyncio.run(main_async(["tr", "en"] if lang == "both" else [lang]))


if __name__ == "__main__":
    main()
