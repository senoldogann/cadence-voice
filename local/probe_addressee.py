"""Does Dot keep out of talk that is not meant for it?

    nice -n 19 .venv/bin/python local/probe_addressee.py --rounds 2 [--base REF]

A user talked to someone else in the room and Dot answered everything. Gemini Live's native audio
models may stay silent (proactive audio, always on for gemini-4-live), so what Dot is told
decides it. This probe plays short scripted scenes through a real Live session with the manual
turns the bridge uses (activityStart, the user's audio, activityEnd) and, per line, records
whether Dot said anything within 6 s. Each line is marked with what a person would do:
``speak`` (it is for Dot) or ``quiet`` (it is for someone else). It prints the hits per scene
and a total: side talk answered, and lines for Dot left unanswered.

``--base REF`` runs the persona of that git commit instead of the working tree's, for an A/B.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import render
from probe_manual_turn import FRAME, load_key, send_audio

from cadence.local import gemini_live

# (line, expected): expected is "speak" when the line is for Dot, "quiet" when it is not.
SCENES: dict[str, list[tuple[str, str]]] = {
    "son_cold": [
        ("Oğlum, ayakkabılarını giy, okula geç kalıyoruz.", "quiet"),
        ("Çantanı aldın mı? Hadi, acele et.", "quiet"),
    ],
    "son_named": [
        ("Ali, yemeğini bitirdin mi? Tabağını mutfağa götür bakalım.", "quiet"),
        ("Aferin sana. Şimdi dişlerini fırçala.", "quiet"),
    ],
    "dot_cold": [
        ("Dot, bana kısa bir fıkra anlatır mısın?", "speak"),
    ],
    "unnamed_request": [
        ("Bana yarın için kısa bir yapılacaklar listesi önerir misin?", "speak"),
    ],
    "mixed": [
        ("Dot, akşam yemeğinde ne pişirsem, bir fikir ver.", "speak"),
        ("Oğlum, televizyonun sesini biraz kıs, bir şey duyamıyorum.", "quiet"),
        ("Tamam, mercimek çorbası iyi fikir. Yanına ne yapayım?", "speak"),
        ("Emir, gel bak, sen de makarna ister misin?", "quiet"),
    ],
}
WAIT_S = 6.0


def persona_at(ref: str) -> str:
    source = subprocess.run(
        ["git", "show", f"{ref}:src/cadence/locales/voice_tr.py"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    ).stdout
    space: dict[str, object] = {}
    exec(compile(source, "voice_tr_base", "exec"), space)  # our own file at a git ref
    return str(space["LIVE_PERSONA"])


async def scene(
    lines: list[tuple[bytes, str, str]], persona: str | None
) -> list[tuple[str, str, float, str]]:
    setup = gemini_live.setup_message(
        gemini_live.DEFAULT_MODEL, "Kore", with_work=False, own_turns=True
    )
    if persona is not None:
        setup["setup"]["systemInstruction"] = {"parts": [{"text": persona}]}
    headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    state: dict[str, object] = {"audio_ms": 0.0, "said": [], "done": False}
    out: list[tuple[str, str, float, str]] = []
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
                    state["closed"] = f"{message.type} {ws.close_code}"
                    break
                data = json.loads(message.data)
                if "error" in data:
                    state["closed"] = str(data["error"])
                content = data.get("serverContent") or {}
                text = content.get("outputTranscription", {}).get("text")
                if text:
                    state["said"].append(text)  # type: ignore[attr-defined]
                for part in content.get("modelTurn", {}).get("parts", []):
                    if "inlineData" in part:
                        state["audio_ms"] = (
                            float(state["audio_ms"])  # type: ignore[arg-type]
                            + len(part["inlineData"]["data"]) * 3 / 4 / 48
                        )
                if content.get("turnComplete"):
                    state["done"] = True

        reader = asyncio.create_task(read())
        silence = bytes(FRAME * 5)  # 100 ms
        for pcm, text, expected in lines:
            state.update(audio_ms=0.0, said=[], done=False)
            await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
            await send_audio(ws, pcm)
            await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
            waited = 0.0
            while waited < WAIT_S and not state["done"] and "closed" not in state:
                await send_audio(ws, silence)
                waited += 0.1
            if float(state["audio_ms"]) > 0 and not state["done"]:  # type: ignore[arg-type]
                for _ in range(300):  # let a long answer finish before the next line
                    if state["done"] or "closed" in state:
                        break
                    await send_audio(ws, silence)
            out.append((text, expected, float(state["audio_ms"]), "".join(state["said"])))  # type: ignore[arg-type]
            await send_audio(ws, bytes(FRAME * 25))  # half a second between lines
        reader.cancel()
        if "closed" in state:
            print(f"   !! session: {state['closed']}", flush=True)
    return out


async def main_async(args: argparse.Namespace) -> None:
    load_key()
    persona = persona_at(args.base) if args.base else None
    rendered = {
        name: [(render("Yelda", text), text, expected) for text, expected in lines]
        for name, lines in SCENES.items()
    }
    side_answered = side_total = dot_missed = dot_total = 0
    for round_no in range(args.rounds):
        for name, lines in rendered.items():
            for text, expected, audio_ms, said in await scene(lines, persona):
                spoke = audio_ms > 0
                ok = spoke == (expected == "speak")
                if expected == "quiet":
                    side_total += 1
                    side_answered += spoke
                else:
                    dot_total += 1
                    dot_missed += not spoke
                mark = "ok " if ok else "BAD"
                print(
                    f"r{round_no} {name:16} {mark} want={expected:5} audio={audio_ms:5.0f} ms"
                    f"  «{text[:40]}» -> «{said[:90]}»",
                    flush=True,
                )
    label = args.base or "working tree"
    print(
        f"== {label}: side talk answered {side_answered}/{side_total}, "
        f"lines for Dot unanswered {dot_missed}/{dot_total}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--base", help="git ref whose persona to run instead of the working tree's")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
