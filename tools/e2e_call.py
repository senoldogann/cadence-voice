"""A synthetic caller: joins a real LiveKit room, talks to the running agent worker, and measures.

It is the end-to-end check that no unit test can be: real LiveKit transport, real speech
providers, real turn detection. The caller's voice comes from the project's own TTS chain, so no
audio file is needed, and the agent's answer is transcribed again to see what it said.

    uv run python -m cadence dev --no-reload &       # the worker, in another terminal
    uv run python tools/e2e_call.py                  # 3 chat turns and 3 bot-tool turns
    uv run python tools/e2e_call.py --turns 5 --barge-in --save-audio samples/after

For every turn it prints the time from the last sample of the caller's speech to the first
audible sound of the agent ("first sound"), the words the agent said, and, per kind of turn, the
median. "chat" turns need no tool; "tool" turns ask for something only the bot system can do, so
they show what a caller hears while the agent works. Speech here is synthetic and clean: the
numbers show the pipeline and the network, not how the agent copes with a noisy microphone. Use
them as a regression signal on one machine in one sitting, not as a benchmark.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import statistics
import time
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents.utils import http_context

from cadence.backchannel_audio import MIXER_SAMPLE_RATE, synthesize_to_frames
from cadence.locales import Locale, get_locale
from cadence.providers.build import REGISTRY
from cadence.providers.spec import Kind, resolve
from cadence.settings import Settings

FRAME_S = 0.02
#: RMS of a 16-bit frame above which the agent counts as speaking (background hiss is far below).
SPEAKING_RMS = 600.0
#: How long the agent must be quiet before its turn counts as over.
TURN_END_QUIET_S = 1.6

# What the synthetic caller says. Test data, not product copy, hence not in a locale.
CHAT = {
    "tr": [
        "Merhaba, nasılsın bugün?",
        "Bugün biraz yorgunum, sen ne yapıyorsun?",
        "Sence akşam yemeğinde makarna mı pilav mı daha iyi olur?",
        "Hafta sonu için güzel bir fikrin var mı?",
        "Bana kısa bir fıkra anlatır mısın?",
    ],
    "en": [
        "Hello, how are you today?",
        "I'm a bit tired today, what are you up to?",
        "Do you think pasta or rice is better for dinner?",
        "Do you have a nice idea for the weekend?",
        "Could you tell me a short joke?",
    ],
}
TOOL = {
    "tr": [
        "Yarınki toplantımı takvime ekler misin?",
        "Son siparişimin durumunu kontrol edebilir misin?",
        "Bu ayki harcamalarımın toplamı ne kadar?",
        "Randevumu cumaya alabilir misin?",
        "Faturamın ödenip ödenmediğine bakar mısın?",
    ],
    "en": [
        "Could you add tomorrow's meeting to my calendar?",
        "Can you check the status of my last order?",
        "How much did I spend this month in total?",
        "Can you move my appointment to Friday?",
        "Could you check whether my invoice has been paid?",
    ],
}
INTERRUPTIONS = {
    "tr": "Dur, bir saniye, bir şey sormam gerekiyor.",
    "en": "Wait, one second, I need to ask something.",
}
LONG_REQUEST = {
    "tr": "İstanbul'un tarihini baştan sona, bütün dönemleriyle uzun uzun anlatır mısın?",
    "en": "Please tell me the whole history of Istanbul at length, period by period.",
}


def rms(frame: rtc.AudioFrame) -> float:
    samples = array("h")
    samples.frombytes(bytes(frame.data))
    return math.sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0


@dataclass
class AgentAudio:
    """What the caller hears from the agent: when it was speaking, and the audio itself."""

    started: asyncio.Event = field(default_factory=asyncio.Event)
    speaking_since: float | None = None
    last_loud_at: float = 0.0
    first_loud_at: float | None = None
    frames: list[rtc.AudioFrame] = field(default_factory=list)
    levels: list[tuple[float, float]] = field(default_factory=list)  # (arrival time, frame RMS)

    def hear(self, frame: rtc.AudioFrame) -> None:
        now = time.monotonic()
        self.frames.append(frame)
        level = rms(frame)
        self.levels.append((now, level))
        if level >= SPEAKING_RMS:
            self.last_loud_at = now
            if self.first_loud_at is None:
                self.first_loud_at = now
                self.started.set()
            if self.speaking_since is None:
                self.speaking_since = now
        elif self.speaking_since is not None and now - self.last_loud_at > TURN_END_QUIET_S:
            self.speaking_since = None

    def quiet_for(self) -> float:
        return time.monotonic() - self.last_loud_at if self.first_loud_at else 0.0

    def reset(self) -> None:
        self.started.clear()
        self.speaking_since = None
        self.first_loud_at = None
        self.frames.clear()
        self.levels.clear()


class Caller:
    def __init__(self, room: rtc.Room, source: rtc.AudioSource, heard: AgentAudio) -> None:
        self.room, self.source, self.heard = room, source, heard
        self._silence = rtc.AudioFrame.create(
            MIXER_SAMPLE_RATE, 1, int(MIXER_SAMPLE_RATE * FRAME_S)
        )

    async def silence(self, seconds: float) -> None:
        for _ in range(int(seconds / FRAME_S)):
            await self.source.capture_frame(self._silence)

    async def speak(self, frames: list[rtc.AudioFrame]) -> float:
        """Play speech into the room; returns the monotonic time its last sample was sent."""
        for frame in frames:
            await self.source.capture_frame(frame)
        await self.source.wait_for_playout()
        return time.monotonic()

    async def wait_for_agent(self, *, within_s: float) -> bool:
        """Keep the line open with silence (a real microphone never stops) until the agent talks."""
        deadline = time.monotonic() + within_s
        while time.monotonic() < deadline and not self.heard.started.is_set():
            await self.silence(FRAME_S * 5)
        return self.heard.started.is_set()

    async def wait_for_turn_end(self, *, within_s: float) -> None:
        deadline = time.monotonic() + within_s
        while time.monotonic() < deadline:
            await self.silence(0.1)
            if self.heard.first_loud_at and self.heard.quiet_for() > TURN_END_QUIET_S:
                return


@dataclass
class Turn:
    kind: str
    said: str
    answered: bool
    first_sound_ms: float
    reply: str
    audio: list[rtc.AudioFrame]
    sounds: list[tuple[float, float]]  # (start, end) in ms after the caller stopped


def sound_segments(
    levels: list[tuple[float, float]], origin: float, *, gap_s: float = 0.25
) -> list[tuple[float, float]]:
    """Runs of audible audio, merged across gaps shorter than ``gap_s``, as ms after ``origin``."""
    runs: list[list[float]] = []
    for at, level in levels:
        if level < SPEAKING_RMS:
            continue
        if runs and at - runs[-1][1] <= gap_s:
            runs[-1][1] = at
        else:
            runs.append([at, at])
    return [((a - origin) * 1000, (b - origin) * 1000) for a, b in runs]


def make_voice(cfg: Settings, locale: Locale) -> Any:
    """The caller's voice: the primary of the project's TTS chain. One instance for the whole run,
    because every instance opens its own connections and the free LiveKit Inference plan allows
    only five at a time."""
    resolution = resolve(Kind.TTS, cfg.chain_for(Kind.TTS), os.environ)
    if resolution.primary is None:
        raise SystemExit(resolution.describe_shortfall())
    return REGISTRY[(Kind.TTS, resolution.primary.vendor)](resolution.primary, cfg, locale)


async def render_voice(voice: Any, text: str) -> list[rtc.AudioFrame]:
    return await synthesize_to_frames(voice, text)  # type: ignore[no-any-return]


async def transcribe(cfg: Settings, locale: Locale, frames: list[rtc.AudioFrame]) -> str:
    from livekit.agents import stt

    resolution = resolve(Kind.STT, cfg.chain_for(Kind.STT), os.environ)
    if resolution.primary is None or not frames:
        return ""
    engine: Any = REGISTRY[(Kind.STT, resolution.primary.vendor)](resolution.primary, cfg, locale)
    if not engine.capabilities.streaming:
        event = await engine.recognize(
            buffer=rtc.combine_audio_frames(frames), language=locale.code
        )
        return str(event.alternatives[0].text) if event.alternatives else ""
    stream = engine.stream(language=locale.code)
    heard = ""
    try:
        for frame in frames:
            stream.push_frame(frame)
        stream.end_input()
        async for event in stream:
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                heard = f"{heard} {event.alternatives[0].text}".strip()
    finally:
        await stream.aclose()
    return heard


async def join(room_name: str) -> tuple[rtc.Room, rtc.AudioSource, AgentAudio]:
    token = (
        api.AccessToken()
        .with_identity("e2e-caller")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )
    room = rtc.Room()
    heard = AgentAudio()
    listeners: list[asyncio.Task[None]] = []

    async def listen(track: rtc.Track) -> None:
        async for event in rtc.AudioStream(track, sample_rate=MIXER_SAMPLE_RATE, num_channels=1):
            heard.hear(event.frame)

    @room.on("track_subscribed")
    def _on_track(track: rtc.Track, *_: Any) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            listeners.append(asyncio.create_task(listen(track)))

    await room.connect(os.environ["LIVEKIT_URL"], token)
    source = rtc.AudioSource(MIXER_SAMPLE_RATE, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("e2e-microphone", source),
        rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
    )
    return room, source, heard


def save_wav(path: Path, frames: list[rtc.AudioFrame]) -> None:
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(MIXER_SAMPLE_RATE)
        out.writeframes(b"".join(bytes(frame.data) for frame in frames))


async def converse(
    caller: Caller,
    cfg: Settings,
    locale: Locale,
    kind: str,
    text: str,
    speech: list[rtc.AudioFrame],
    *,
    timeout_s: float,
) -> Turn:
    """One exchange: the caller says ``text`` (already rendered as ``speech``); returns when the
    agent has finished answering."""
    heard = caller.heard
    heard.reset()
    spoke_until = await caller.speak(speech)
    answered = await caller.wait_for_agent(within_s=timeout_s)
    first_ms = (
        (heard.first_loud_at - spoke_until) * 1000 if answered and heard.first_loud_at else math.nan
    )
    await caller.wait_for_turn_end(within_s=timeout_s)
    audio = list(heard.frames)
    sounds = sound_segments(list(heard.levels), spoke_until)
    return Turn(kind, text, answered, first_ms, await transcribe(cfg, locale, audio), audio, sounds)


def describe(turn: Turn) -> str:
    timing = f"{turn.first_sound_ms:6.0f} ms" if turn.answered else "  no answer"
    heard = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in turn.sounds[:4])
    return (
        f"  {turn.kind:4} {timing}  you: {turn.said}\n"
        f"                  sound (ms after you stopped): {heard}\n"
        f"                  agent: {turn.reply}"
    )


def summarize(turns: list[Turn]) -> list[str]:
    lines: list[str] = []
    for kind in ("chat", "tool"):
        values = [t.first_sound_ms for t in turns if t.kind == kind and t.answered]
        missing = sum(1 for t in turns if t.kind == kind and not t.answered)
        if values:
            lines.append(
                f"  {kind}: median {statistics.median(values):.0f} ms, best {min(values):.0f}, "
                f"worst {max(values):.0f} over {len(values)} turns"
                + (f", {missing} unanswered" if missing else "")
            )
    return lines


async def run(args: argparse.Namespace) -> int:
    cfg = Settings.from_env()
    locale = get_locale(args.language or cfg.language)
    cfg = cfg.with_overrides(language=locale.code)
    room_name = f"e2e-{int(time.time())}"
    save_to = Path(args.save_audio) if args.save_audio else None
    turns: list[Turn] = []
    verdicts: list[tuple[str, bool, str]] = []

    script = [
        (kind, pool[locale.code][i % len(pool[locale.code])])
        for i in range(args.turns)
        for kind, pool in (("chat", CHAT), ("tool", TOOL))
    ]
    if args.say:
        script = [("chat", args.say)]

    async with http_context.open():
        # Everything the caller will say is rendered before the call starts: LiveKit Inference's
        # free plan allows 5 concurrent TTS connections, and the agent needs them during the call.
        voice = make_voice(cfg, locale)
        voices = {text: await render_voice(voice, text) for _, text in script}
        long_request = await render_voice(voice, LONG_REQUEST[locale.code])
        interruption = await render_voice(voice, INTERRUPTIONS[locale.code])
        await voice.aclose()
        room, source, heard = await join(room_name)
        caller = Caller(room, source, heard)
        try:
            print(f"joined {room_name}; waiting for the agent's greeting")
            greeted = await caller.wait_for_agent(within_s=args.timeout)
            verdicts.append(("agent greets on join", greeted, ""))
            if not greeted:
                return report(verdicts, [])
            greeting = list(heard.frames)
            await caller.wait_for_turn_end(within_s=args.timeout)
            if save_to:
                save_wav(save_to / "greeting.wav", greeting)

            for index, (kind, text) in enumerate(script, start=1):
                turn = await converse(
                    caller, cfg, locale, kind, text, voices[text], timeout_s=args.timeout
                )
                turns.append(turn)
                print(describe(turn), flush=True)
                if save_to:
                    save_wav(save_to / f"{index:02d}-{kind}.wav", turn.audio)
                verdicts.append(
                    (
                        f"agent answers turn {index} ({kind})",
                        turn.answered and bool(turn.reply.strip()),
                        "",
                    )
                )

            if args.barge_in:
                verdicts.append(
                    await barge_in(caller, long_request, interruption, timeout_s=args.timeout)
                )
            await asyncio.sleep(1.0)
        finally:
            await room.disconnect()
    return report(verdicts, summarize(turns))


async def barge_in(
    caller: Caller,
    long_request: list[rtc.AudioFrame],
    interruption: list[rtc.AudioFrame],
    *,
    timeout_s: float,
) -> tuple[str, bool, str]:
    """Ask for a long answer, talk over it, and time how long the agent keeps going."""
    name = "agent stops when interrupted"
    heard = caller.heard
    heard.reset()
    await caller.speak(long_request)
    if not await caller.wait_for_agent(within_s=timeout_s):
        return name, False, "agent never started the long answer"
    await asyncio.sleep(2.0)  # let the agent get well into its answer
    still_talking = heard.speaking_since is not None
    heard.last_loud_at = 0.0
    interrupted_at = time.monotonic()
    speech = asyncio.create_task(caller.speak(interruption))
    # Polling a level meter, not waiting for an event: there is nothing to await.
    while time.monotonic() - interrupted_at < 6 and not (  # noqa: ASYNC110
        heard.last_loud_at and time.monotonic() - heard.last_loud_at > 0.4
    ):
        await asyncio.sleep(0.02)
    stop_ms = (heard.last_loud_at - interrupted_at) * 1000 if heard.last_loud_at else 0.0
    await speech
    return (
        name,
        still_talking and stop_ms < 2500,
        f"was talking: {still_talking}; kept going {stop_ms:.0f} ms after the caller began",
    )


def report(verdicts: list[tuple[str, bool, str]], summary: list[str]) -> int:
    print()
    for line in summary:
        print(line)
    for name, ok, detail in verdicts:
        print(f"  {'✓' if ok else '✗'} {name}" + (f": {detail}" if detail else ""))
    failed = [name for name, ok, _ in verdicts if not ok]
    print("\nResult:", "all checks passed" if not failed else f"FAILED ({', '.join(failed)})")
    return 1 if failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--language", choices=sorted(CHAT), help="default: CADENCE_LANGUAGE")
    parser.add_argument("--turns", type=int, default=3, help="chat turns and tool turns, each")
    parser.add_argument("--barge-in", action="store_true", help="also interrupt a long answer")
    parser.add_argument("--say", help="one custom turn instead of the built-in script")
    parser.add_argument("--save-audio", help="directory for the agent's replies as WAV files")
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="seconds to wait per agent turn"
    )
    args = parser.parse_args()
    load_dotenv(".env")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
