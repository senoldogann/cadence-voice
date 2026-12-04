"""Can the bridge tell Gemini Live how much of a cut answer the user really heard?

    nice -n 19 .venv/bin/python local/probe_heard_note.py --rounds 2

Gemini keeps in its history everything it generated before an interruption, not what the
user heard (it streams ahead of the speaker). The bridge knows the second Dot went quiet, so it
could add a note to the user's turn. This probe asks for a long answer, lets ~3 s of it come
in, cuts in with "Pardon, en son ne dedin?" (activityStart, manual turns as the bridge runs
them) and, in the "note" run, sends a ``clientContent`` note (turnComplete false) right after
the activityStart naming the part that was heard. It prints whether Google accepted it (no
error, no closed socket) and what Dot says it said last, next to the heard and unheard parts.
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


def note(heard: str) -> dict[str, object]:
    text = (
        "[Bağlam notu, kullanıcının sözü değil: kullanıcı seni böldü. Son cevabından yalnızca "
        f"şu kısmı duydu: «{heard}». Gerisini duymadı; onu söylemiş sayma.]"
    )
    return {
        "clientContent": {
            "turns": [{"role": "user", "parts": [{"text": text}]}],
            "turnComplete": False,
        }
    }


async def run(with_note: bool, question: bytes, barge: bytes) -> None:
    setup = gemini_live.setup_message(
        gemini_live.DEFAULT_MODEL, "Kore", with_work=False, own_turns=True
    )
    headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    said: list[str] = []
    state: dict[str, object] = {"audio_ms": 0.0, "phase": "answer", "reply": [], "done": False}
    async with (
        aiohttp.ClientSession() as http,
        http.ws_connect(gemini_live.URL, headers=headers, heartbeat=20) as ws,
    ):
        await ws.send_str(json.dumps(setup))
        reply = await ws.receive(timeout=15)
        assert "setupComplete" in str(reply.data), reply.data

        async def read() -> None:
            async for message in ws:
                if (
                    message.type != aiohttp.WSMsgType.TEXT
                    and message.type != aiohttp.WSMsgType.BINARY
                ):
                    state["closed"] = f"{message.type} {message.data!r} {ws.close_code}"
                    break
                data = json.loads(message.data)
                if "error" in data:
                    state["error"] = data["error"]
                content = data.get("serverContent") or {}
                if content.get("interrupted"):
                    state["interrupted"] = True
                text = content.get("outputTranscription", {}).get("text")
                if text:
                    (said if state["phase"] == "answer" else state["reply"]).append(text)  # type: ignore[union-attr]
                for part in content.get("modelTurn", {}).get("parts", []):
                    if "inlineData" in part and state["phase"] == "answer":
                        state["audio_ms"] = (
                            float(state["audio_ms"]) + len(part["inlineData"]["data"]) * 3 / 4 / 48
                        )
                if content.get("turnComplete") and state["phase"] == "reply" and state["reply"]:
                    state["done"] = True
            else:
                state["closed"] = f"closed {ws.close_code}"

        reader = asyncio.create_task(read())
        silence = bytes(FRAME * 5)
        await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
        await send_audio(ws, question)
        await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
        for _ in range(300):  # until ~3 s of the answer has come in
            if float(state["audio_ms"]) >= 3000:  # type: ignore[arg-type]
                break
            await send_audio(ws, silence)
        await asyncio.sleep(0.5)
        generated = "".join(said)
        # the user heard about the first 3 s; Gemini had generated more by then
        heard = generated[: max(1, len(generated) * 2 // 5)].rsplit(" ", 1)[0]
        state["phase"] = "reply"
        await ws.send_str(json.dumps({"realtimeInput": {"activityStart": {}}}))
        if with_note:
            await ws.send_str(json.dumps(note(heard)))
        await send_audio(ws, barge)
        await ws.send_str(json.dumps({"realtimeInput": {"activityEnd": {}}}))
        for _ in range(400):
            if state["done"] or "closed" in state or "error" in state:
                break
            await send_audio(ws, silence)
        reader.cancel()
    print(f"== {'note' if with_note else 'none'}: generated {state['audio_ms']:.0f} ms of audio")
    print(f"   heard:   …{heard[-120:]}")
    print(f"   unheard: {generated[len(heard) :][:160]}…")
    print(f"   reply:   {''.join(state['reply'])[:300]}")  # type: ignore[arg-type]
    print(f"   errors:  {state.get('error')} closed: {state.get('closed')}", flush=True)


async def main_async(args: argparse.Namespace) -> None:
    load_key()
    question = render("Yelda", "Bana İstanbul'un tarihini uzun uzun anlatır mısın?")
    barge = render("Yelda", "Pardon, en son ne dedin? Kaçırdım.")
    for _ in range(args.rounds):
        for with_note in (True, False):
            await run(with_note, question, barge)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
