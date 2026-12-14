"""The WebSocket protocol between a page (or any client) and the local voice server.

Binary frames carry audio, text frames carry JSON control messages.

client -> server
    text                  only when the server was given ``authenticate``: the first frame, before
                          hello and before any audio. The server consumes it (a one-time ticket;
                          it must not travel in the URL) and closes with 1008 unless the check
                          accepts. It is not audio and not a control message. Without that check
                          there is no such frame.
    binary                raw microphone audio: 16 kHz mono signed 16-bit little endian, any size
    {"type": "hello"}     the client's hello, after the ticket when there is one; the server
                          answers with its own hello
    /ws?voice=NAME        the voice the page picked (servers that offer a choice read it)
    {"type": "played", "id": n, "ms": m}   how much of speech ``n`` the speaker has played so far

server -> client
    binary                speech audio: 24 kHz mono signed 16-bit little endian, in order
    {"type": "speech", "phase": "start"|"end", "id": n}   a stretch of speech begins or ends
    {"type": "stop"}      drop everything queued for playback at once (the user spoke up)
    {"type": "state", "state": "listening"|"thinking"|"speaking"}
    {"type": "caption", "who": "user"|"agent", "text": "...", "final": bool}

Kept in one pure module so that the page, the server and the tests agree on the words.
"""

from __future__ import annotations

import json
from typing import Any, Literal

MIC_RATE = 16_000
SPEAKER_RATE = 24_000

State = Literal["listening", "thinking", "speaking"]
STATES: tuple[State, ...] = ("listening", "thinking", "speaking")


def encode(**message: Any) -> str:
    return json.dumps(message, ensure_ascii=False, separators=(",", ":"))


def hello() -> str:
    return encode(type="hello", mic_rate=MIC_RATE, speaker_rate=SPEAKER_RATE)


def speech(phase: Literal["start", "end"], speech_id: int) -> str:
    return encode(type="speech", phase=phase, id=speech_id)


def stop() -> str:
    return encode(type="stop")


def turns(*, own: bool) -> str:
    """Whether the server decides when the user takes the floor (and says `resume` after a
    backchannel) or Google does (the page brings the voice back by itself)."""
    return encode(type="turns", own=own)


def listening(rules: dict[str, Any]) -> str:
    """The language the page weighs its listening sounds with (``LiveCopy.listening``)."""
    return encode(type="listening", **rules)


def pause() -> str:
    """The user explicitly asked to wait. Keep queued audio until resume or stop."""
    return encode(type="pause")


def resume() -> str:
    """The voice that paused Dot was a backchannel or a noise: Dot goes on where it was."""
    return encode(type="resume")


def state(name: State) -> str:
    return encode(type="state", state=name)


def acks(folder: str = "default") -> str:
    """Ask the page to play its own listening sounds (``static/acks/<folder>/``, next to
    ``cadence-voice.js``, recorded in the voice that answers) while the voice is slow to start."""
    return encode(type="acks", folder=folder)


def gate(*, is_open: bool) -> str:
    """The speech gate heard a person start (open) or stop (closed) talking."""
    return encode(type="gate", open=is_open)


def working(*, on: bool) -> str:
    """A task runs for the user (on) or ended (off): the page fills a long silence meanwhile."""
    return encode(type="working", on=on)


def progress() -> str:
    """A progress line went to the model during a task; it speaks it in about a second, so the
    page holds its own work murmur meanwhile."""
    return encode(type="progress")


def caption(who: Literal["user", "agent"], text: str, *, final: bool) -> str:
    return encode(type="caption", who=who, text=text, final=final)


def decode(text: str) -> dict[str, Any]:
    """A client's control message; anything that is not a JSON object with a ``type`` is refused."""
    message = json.loads(text)
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise ValueError("a control message is a JSON object with a string 'type'")
    return message
