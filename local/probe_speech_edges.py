"""Where does each spoken piece begin and end, and are all of its words still there?

    nice -n 19 .venv/bin/python local/probe_speech_edges.py            # Turkish
    nice -n 19 .venv/bin/python local/probe_speech_edges.py --lang en  # English

Thirty short answers go through the Pocket TTS wrapper as the session uses it. Per piece: the time
to the first chunk, the quiet before the first sound, the quiet after the last sound and the pause
the wrapper put after it, and what Apple dictation hears in the sound. Six pairs are then read back
the way the session plays them: the pause between two pieces, none after the last.

Dictation writes numbers as digits and "Tabii" as "Tabi", so those lines differ on any voice.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import time

import numpy as np
from scipy.signal import resample_poly

from cadence.local.apple import AppleSpeechToText
from cadence.local.pocket import PocketEnglishTTS, PocketTurkishTTS
from cadence.local.protocol import MIC_RATE, SPEAKER_RATE

WINDOW = SPEAKER_RATE // 100
LOUD_RMS = 0.01
Speaker = PocketTurkishTTS | PocketEnglishTTS
PIECES = [
    "Ankara.",
    "Olur.",
    "Evet.",
    "Tabii,",
    "Anlıyorum,",
    "Dört eder.",
    "Sanırım öyle.",
    "Harika!",
    "Merhaba!",
    "Tamam.",
    "Peki,",
    "Elbette,",
    "Bence de.",
    "Çok güzel.",
    "Neden olmasın?",
    "İyiyim, teşekkürler.",
    "Zor bir gün geçirmişsin,",
    "Harika bir fikir!",
    "Fıkra mı istiyorsun?",
    "Sence de öyle değil mi?",
    "Bugün için ben çay öneririm.",
    "Şimdi ikisi de çok güzel olur.",
    "Yarın sabah erken kalkman gerekiyor,",
    "Elbette, sana uzun bir masal anlatırım.",
    "Bir zamanlar, uzaklarda, yıldızların arasında küçük bir köy varmış.",
    "Hafta sonu için güzel bir plan yapmak istersen birkaç fikir verebilirim.",
    "Türkiye'nin başkenti Ankara'dır.",
    "Bir saat altmış dakikadır.",
    "Biraz dinlenmek iyi gelir.",
    "Kahve mi, çay mı?",
]
PAIRS = [
    ("Zor bir gün geçirmişsin,", "biraz dinlenmek iyi gelir."),
    ("Elbette, sana uzun bir masal anlatırım.", "Bir zamanlar küçük bir köy varmış."),
    ("Tabii,", "bugün için ben çay öneririm."),
    ("Harika bir fikir!", "Ne zaman başlamak istersin?"),
    ("Yarın sabah erken kalkman gerekiyor,", "o yüzden erken yat."),
    ("Türkiye'nin başkenti Ankara'dır.", "Nüfusu beş milyondan fazladır."),
]

ENGLISH_PIECES = [
    "Paris.",
    "Sure.",
    "Yes.",
    "Of course,",
    "I see,",
    "That makes four.",
    "I think so.",
    "Great!",
    "Hello!",
    "Okay.",
    "Well,",
    "Certainly,",
    "I agree.",
    "That's lovely.",
    "Why not?",
    "I'm fine, thanks.",
    "Sounds like a hard day,",
    "What a great idea!",
    "Do you want a joke?",
    "Don't you think so?",
    "For today I'd suggest some tea.",
    "Both would be nice right now.",
    "You need to get up early tomorrow,",
    "Of course, I'll tell you a long story.",
    "Once upon a time, far away, there was a small village among the stars.",
    "If you want to make a nice plan for the weekend I can give you a few ideas.",
    "The capital of France is Paris.",
    "An hour has sixty minutes.",
    "A little rest will do you good.",
    "Coffee or tea?",
]
ENGLISH_PAIRS = [
    ("Sounds like a hard day,", "a little rest will do you good."),
    ("Of course, I'll tell you a long story.", "Once upon a time there was a small village."),
    ("Sure,", "for today I'd suggest some tea."),
    ("What a great idea!", "When do you want to start?"),
    ("You need to get up early tomorrow,", "so go to bed early."),
    ("The capital of France is Paris.", "More than two million people live there."),
]


def words(text: str) -> list[str]:
    """Lower-cased words without punctuation; Turkish dotted and dotless i kept apart."""
    return re.sub(r"[^\w\s]", "", text.replace("I", "ı").replace("İ", "i").lower()).split()


def english_words(text: str) -> list[str]:
    return re.sub(r"[^\w\s']", "", text.lower()).split()


def samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32767.0


def quiet_edges_ms(sound: np.ndarray) -> tuple[int, int]:
    """Quiet before the first and after the last 10 ms window that is loud."""
    count = len(sound) // WINDOW
    rms = np.sqrt((sound[: count * WINDOW].reshape(count, WINDOW) ** 2).mean(axis=1))
    loud = np.flatnonzero(rms >= LOUD_RMS)
    if not loud.size:
        return -1, -1
    return int(loud[0]) * 10, (count - 1 - int(loud[-1])) * 10


def split_pause(chunks: list[bytes]) -> tuple[np.ndarray, float]:
    """The sound of a piece, and the seconds of digital silence that follow it."""
    sound = list(chunks)
    pause_bytes = 0
    while sound and not sound[-1].strip(b"\0"):
        pause_bytes += len(sound.pop())
    return samples(b"".join(sound)), pause_bytes / 2 / SPEAKER_RATE


async def render(tts: Speaker, text: str) -> tuple[list[bytes], float]:
    started = time.perf_counter()
    first_s = 0.0
    chunks: list[bytes] = []
    async for chunk in tts.synthesize(text):
        if not chunks:
            first_s = time.perf_counter() - started
        chunks.append(chunk)
    return chunks, first_s


class Ears:
    """Apple dictation as a listener: everything it makes of one stretch of audio."""

    def __init__(self, locale: str) -> None:
        self._stt = AppleSpeechToText(locale)
        self._finals: list[str] = []
        self._reader: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await self._stt.start()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for transcript in self._stt.transcripts():
            if transcript.kind == "final" and transcript.text:
                self._finals.append(transcript.text)

    async def hear(self, sound: np.ndarray) -> str:
        self._finals.clear()
        mic = resample_poly(sound, MIC_RATE, SPEAKER_RATE)
        pcm = (np.clip(mic, -1, 1) * 32767).astype("<i2").tobytes()
        step = MIC_RATE * 2 // 10
        for offset in range(0, len(pcm), step):
            await self._stt.feed(pcm[offset : offset + step])
            await asyncio.sleep(0.05)  # twice real time
        await self._stt.end_utterance()
        heard = -1
        while heard != len(self._finals):  # until nothing new has come for a while
            heard = len(self._finals)
            await asyncio.sleep(0.9)
        return " ".join(self._finals)

    async def aclose(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        await self._stt.aclose()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", choices=["tr", "en"], default="tr")
    lang = parser.parse_args().lang
    logging.disable(logging.CRITICAL)
    tts: Speaker = PocketTurkishTTS(seed=1000) if lang == "tr" else PocketEnglishTTS()
    pieces, pairs = (PIECES, PAIRS) if lang == "tr" else (ENGLISH_PIECES, ENGLISH_PAIRS)
    split = words if lang == "tr" else english_words
    started = time.perf_counter()
    await tts.warm_up()
    print(f"loaded and warmed up in {time.perf_counter() - started:.1f} s", flush=True)
    ears = Ears("tr-TR" if lang == "tr" else "en-US")
    await ears.start()
    exact = 0
    first_ms: list[float] = []
    before_ms: list[int] = []
    after_ms: list[float] = []
    for text in pieces:
        chunks, first_s = await render(tts, text)
        sound, pause_s = split_pause(chunks)
        lead, trail = quiet_edges_ms(sound)
        heard = await ears.hear(sound)
        same = split(heard) == split(text)
        exact += same
        first_ms.append(first_s * 1000)
        before_ms.append(lead)
        after_ms.append(trail + pause_s * 1000)
        print(
            f"{text[:40]:40s} first chunk {first_s * 1000:4.0f} ms, sound "
            f"{len(sound) / SPEAKER_RATE * 1000:5.0f} ms, quiet before {lead:3d} ms, after "
            f"{trail:3d} ms + pause {pause_s * 1000:3.0f} ms {'ok  ' if same else 'DIFF'} {heard!r}",
            flush=True,
        )
    print(f"read back exactly: {exact}/{len(pieces)}")
    print(
        f"medians: first chunk {np.median(first_ms):.0f} ms, quiet before "
        f"{np.median(before_ms):.0f} ms, quiet after with the pause {np.median(after_ms):.0f} ms"
    )
    joined = 0
    for one, two in pairs:
        first, _ = await render(tts, one)
        second, _ = await render(tts, two)
        last_sound, _ = split_pause(second)
        heard = await ears.hear(np.concatenate([samples(b"".join(first)), last_sound]))
        same = split(heard) == split(f"{one} {two}")
        joined += same
        print(f"{'ok  ' if same else 'DIFF'} {one!r} + {two!r} -> {heard!r}", flush=True)
    print(f"pairs read back exactly: {joined}/{len(pairs)}")
    await ears.aclose()
    await tts.aclose()


if __name__ == "__main__":
    asyncio.run(main())
