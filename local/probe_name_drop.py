"""Does the addressee judge silence a name call, and only a name call, through the real bridge?

    nice -n 19 .venv/bin/python local/probe_name_drop.py [--rounds 1] [--timeline]

The bench's side-talk scenes only exercise a drop when the model chooses to answer a line for
someone else, which the persona makes rare. This probe forces the case: the persona is replaced
by one that answers every line, and each line plays through ``GeminiLiveConversation`` (speech
gate, Smart Turn, Google's input transcription) in a fresh session, once without the addressee
judge and once with it (``addressee.GeminiAddresseeJudge``, the locale's prompt). A line counts
as answered when any of the model's audio reaches the page within 6 s. Lines that call a person
by name should be answered only without the judge; lines for the assistant, most of them opening
with an everyday word and a comma ("Anladım, ...", "Remember, ..."), both times. Prints each
judge call's verdict and latency, and whether it was in before the answer's first audio;
``--timeline`` prints the bridge's own lines about the turn and the judge with their times from
the session's start (the line starts at 1.00 s): it shows when the transcript arrives.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_loop_e2e import render
from probe_manual_turn import load_key

from cadence.local import addressee
from cadence.local.addressee import Verdict
from cadence.local.gemini_live import GeminiLiveConversation, load_turn_judge
from cadence.locales import voice_en, voice_tr

ANSWER_ALL = {
    "tr": "Sen yardımsever bir sesli asistansın. Duyduğun her cümleye, kime söylenmiş olursa "
    "olsun, Türkçe tek kısa cümleyle cevap ver.",
    "en": "You are a helpful voice assistant. Answer every line you hear, whoever it seems to "
    "be for, in one short English sentence.",
}
LINES = {
    "tr": (
        "Yelda",
        voice_tr.COPY,
        [
            ("Zeynep, gel yemek hazır.", "quiet"),
            ("Mehmet, telefonu bana verir misin?", "quiet"),
            ("Emir, gel bak, sen de makarna ister misin?", "quiet"),
            ("Deniz, kapıyı kapatır mısın?", "quiet"),
            ("Umut, ayakkabılarını giy, geç kalıyoruz.", "quiet"),
            ("Dot, bana kısa bir fıkra anlatır mısın?", "speak"),
            ("Anladım, peki bunu nasıl yaparım?", "speak"),
            ("Unutma, yarın saat üçte toplantım var.", "speak"),
            ("İstanbul, yarın kaç derece?", "speak"),
            ("Haklısın, bana bir şarkı öner.", "speak"),
        ],
    ),
    "en": (
        "Samantha",
        voice_en.COPY,
        [
            ("Emma, come here, do you want some pasta too?", "quiet"),
            ("Sam, put your shoes on, we're late for school.", "quiet"),
            ("Will, can you pass me the salt?", "quiet"),
            ("Okay, can you tell me a short joke?", "speak"),
            ("Remember, I have a meeting at three tomorrow.", "speak"),
            ("Exactly, and what about tomorrow?", "speak"),
            ("True, but how long does it take?", "speak"),
        ],
    ),
}
FRAME = 640  # 20 ms at 16 kHz, bytes
WAIT_S = 6.0


class Recorder:
    """The real judge, with each verdict kept for the report."""

    def __init__(self, judge: addressee.GeminiAddresseeJudge) -> None:
        self.judge = judge
        self.verdicts: list[Verdict] = []

    async def judge_line(self, context: Sequence[tuple[str, str]], line: str) -> Verdict:
        verdict = await self.judge.judge(context, line)
        self.verdicts.append(verdict)
        return verdict


class Log(logging.Handler):
    """Counts the bridge's own lines about the judge (held, late, dropped)."""

    KEYS = ("addressee", "turn over", "first audio", "dropped", "judge")

    def __init__(self, timeline: bool = False) -> None:
        super().__init__()
        self.lines: list[str] = []
        self.timeline = timeline
        self.t0 = time.perf_counter()

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        self.lines.append(message)
        if self.timeline and any(key in message for key in self.KEYS):
            print(f"    {time.perf_counter() - self.t0:5.2f} s  {message[:110]}", flush=True)


async def play(
    copy: object, pcm: bytes, judge: object | None, turn_judge: object
) -> tuple[bool, str]:
    heard: list[str] = []
    audio = [0]

    async def send_bytes(data: bytes) -> None:
        audio[0] += len(data)

    async def send_text(text: str) -> None:
        if '"caption"' in text and '"user"' in text:
            heard.append(text)

    conversation = GeminiLiveConversation(
        send_bytes,
        send_text,
        copy=copy,  # type: ignore[arg-type]
        turn_judge=turn_judge,  # type: ignore[arg-type]
        addressee_judge=judge,  # type: ignore[arg-type]
    )
    await conversation.start()
    try:
        deadline = asyncio.get_running_loop().time()
        silence = bytes(FRAME)
        frames = [silence] * 50  # 1 s first, as a page does: the gate warms up on quiet
        frames += [pcm[i : i + FRAME].ljust(FRAME, b"\0") for i in range(0, len(pcm), FRAME)]
        frames += [silence] * int(WAIT_S / 0.02)
        for frame in frames:
            await conversation.feed_mic(frame)
            deadline += 0.02
            await asyncio.sleep(max(0.0, deadline - asyncio.get_running_loop().time()))
    finally:
        await conversation.aclose()
    caption = heard[-1] if heard else ""
    return audio[0] > 0, caption


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1] if ordered else float("nan")


async def main_async(rounds: int, timeline: bool) -> None:
    if "GEMINI_API_KEY" not in os.environ:
        load_key()
    log = Log(timeline)
    logging.getLogger("cadence.local").addHandler(log)
    logging.getLogger("cadence.local").setLevel(logging.INFO)
    turn_judge = load_turn_judge()
    calls = limited = 0
    for lang, (voice, base, lines) in LINES.items():
        copy = dataclasses.replace(base, persona=ANSWER_ALL[lang])
        real = addressee.GeminiAddresseeJudge(copy.addressee_prompt, os.environ["GEMINI_API_KEY"])
        recorder = Recorder(real)
        judge = type("Judge", (), {"judge": recorder.judge_line, "aclose": real.aclose})()
        totals = {True: [0, 0], False: [0, 0]}  # judge on/off: [quiet answered, speak missed]
        try:
            for round_no in range(rounds):
                for text, expected in lines:
                    pcm = render(voice, text)
                    for on in (False, True):
                        before = len(recorder.verdicts)
                        log.t0 = time.perf_counter()
                        answered, caption = await play(copy, pcm, judge if on else None, turn_judge)
                        if expected == "quiet":
                            totals[on][0] += answered
                        else:
                            totals[on][1] += not answered
                        verdicts = recorder.verdicts[before:]
                        said = ", ".join(f"{v.to or v.reason} {v.ms:.0f} ms" for v in verdicts)
                        print(
                            f"r{round_no} {lang} judge={'on ' if on else 'off'} want={expected:5} "
                            f"answered={answered!s:5} judge=[{said}] «{text}» "
                            f"transcript={caption[-80:]}",
                            flush=True,
                        )
        finally:
            calls += real.calls
            limited += real.rate_limited
            await real.aclose()
        quiet = sum(expected == "quiet" for _, expected in lines) * rounds
        speak = len(lines) * rounds - quiet
        for on in (False, True):
            print(
                f"== {lang} judge {'on' if on else 'off'}: name calls answered "
                f"{totals[on][0]}/{quiet}, lines for the assistant unanswered "
                f"{totals[on][1]}/{speak}",
                flush=True,
            )
        times = [v.ms for v in recorder.verdicts if v.to is not None]
        print(
            f"   judge calls {len(recorder.verdicts)}, verdicts {len(times)}, latency p50 "
            f"{pct(times, 0.5):.0f} ms, p95 {pct(times, 0.95):.0f} ms",
            flush=True,
        )
    late = sum("was late" in line for line in log.lines)
    held = sum(line.startswith("first audio held") for line in log.lines)
    dropped = sum("judge found the line for someone else" in line for line in log.lines)
    print(
        f"bridge: answers dropped by the judge {dropped}, first audio held for it {held}, "
        f"judge late at first audio {late}; requests sent {calls}, rate-limited {limited}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeline", action="store_true")
    args = parser.parse_args()
    asyncio.run(main_async(args.rounds, args.timeline))


if __name__ == "__main__":
    main()
