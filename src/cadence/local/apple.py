"""Apple's on-device speech as engines: Dictation for the ears, system voices for the mouth.

Both run as small long-lived Swift helpers (``swift/``, compiled once by ``swift_build``) that
talk over pipes. Nothing leaves the machine and no key is needed.

The recognizer has two facts that shape this wrapper (see docs/research/local-voice/stt.md):
it only closes an utterance after about 200 ms of *digital* silence keeps flowing, and a final
arrives about 20 ms after that. So ``end_utterance`` pushes a burst of zeros faster than real
time, and the caller must feed zeros, not room noise, between utterances.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import struct
from collections.abc import AsyncIterator

from .engines import Transcript
from .swift_build import helper_path

log = logging.getLogger("cadence.local")

_READY_TIMEOUT_S = 30.0
_SILENCE_BURST = bytes(2 * 16 * 240)  # 240 ms of 16 kHz s16le zeros: past the 200 ms gate


class AppleSpeechToText:
    """On-device dictation in ``locale`` ("tr-TR", "en-US") through ``cadence_stt --mode cycle``."""

    def __init__(self, locale: str = "tr-TR", *, silence_ms: int = 200) -> None:
        self._locale = locale
        self._silence_ms = silence_ms
        self._process: asyncio.subprocess.Process | None = None
        self._queue: asyncio.Queue[Transcript | None] = asyncio.Queue()
        self._reader: asyncio.Task[None] | None = None
        self._errors: asyncio.Task[None] | None = None

    async def start(self) -> None:
        binary = await asyncio.to_thread(helper_path, "cadence_stt")
        self._process = await asyncio.create_subprocess_exec(
            str(binary),
            self._locale,
            "--mode",
            "cycle",
            "--silence-ms",
            str(self._silence_ms),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert self._process.stdout is not None
        assert self._process.stderr is not None
        ready = asyncio.Event()
        self._reader = asyncio.create_task(self._read(self._process.stdout, ready))
        waiting = asyncio.create_task(ready.wait())
        exited = asyncio.create_task(self._process.wait())
        done, _ = await asyncio.wait(
            {waiting, exited}, timeout=_READY_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED
        )
        waiting.cancel()
        if waiting in done:
            exited.cancel()
            self._errors = asyncio.create_task(self._drain(self._process.stderr))
            return
        # It quit (an unsupported language, speech assets it could not install) or never got
        # ready: say why instead of waiting on a recognizer that is not there.
        if exited in done:
            reason = (await self._process.stderr.read()).decode(errors="replace").strip()
        else:
            exited.cancel()
            reason = f"not ready after {_READY_TIMEOUT_S:.0f} s"
        await self.aclose()
        raise RuntimeError(
            f"Apple dictation for {self._locale!r} did not start: {reason or 'no message'}"
            " (the first start of a language downloads its speech model; System Settings >"
            " General > Keyboard > Dictation lists the languages)"
        )

    async def _drain(self, stream: asyncio.StreamReader) -> None:
        """The helper's own complaints, once it runs, go to the log (never a transcript)."""
        async for line in stream:
            log.warning("dictation helper: %s", line.decode(errors="replace").rstrip())

    async def _read(self, stream: asyncio.StreamReader, ready: asyncio.Event) -> None:
        async for line in stream:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("type") == "ready":
                ready.set()
            elif message.get("type") in {"volatile", "final"}:
                await self._queue.put(
                    Transcript(
                        message["type"], message.get("text", ""), float(message.get("audio_ms", 0))
                    )
                )
        await self._queue.put(None)

    async def feed(self, pcm: bytes) -> None:
        process = self._process
        if process is None or process.stdin is None or process.stdin.is_closing():
            return
        process.stdin.write(pcm)
        with contextlib.suppress(ConnectionResetError, BrokenPipeError):
            await process.stdin.drain()

    async def end_utterance(self) -> None:
        await self.feed(_SILENCE_BURST)

    async def transcripts(self) -> AsyncIterator[Transcript]:
        while (item := await self._queue.get()) is not None:
            yield item

    async def aclose(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.stdin is not None:
            process.stdin.close()
        for task in (self._reader, self._errors):
            if task is not None:
                task.cancel()
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


class AppleTextToSpeech:
    """Apple's on-device voice through ``cadence_tts``: 24 kHz mono s16le chunks as it renders."""

    def __init__(self, voice: str = "-", *, rate: float | None = None) -> None:
        self._voice = voice
        self._rate = rate
        self._process: asyncio.subprocess.Process | None = None
        self._streams: dict[int, asyncio.Queue[bytes | None]] = {}
        self._next_id = 0
        self._reader: asyncio.Task[None] | None = None

    async def start(self) -> None:
        binary = await asyncio.to_thread(helper_path, "cadence_tts")
        self._process = await asyncio.create_subprocess_exec(
            str(binary),
            self._voice,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        assert self._process.stdout is not None
        ready = asyncio.Event()
        self._reader = asyncio.create_task(self._read(self._process.stdout, ready))
        await asyncio.wait_for(ready.wait(), _READY_TIMEOUT_S)

    async def _read(self, stream: asyncio.StreamReader, ready: asyncio.Event) -> None:
        try:
            while True:
                header = await stream.readexactly(8)
                speech_id, length = struct.unpack("<II", header)
                payload = await stream.readexactly(length) if length else b""
                if speech_id == 0:
                    ready.set()
                    continue
                queue = self._streams.get(speech_id)
                if queue is not None:
                    await queue.put(payload or None)
        except (asyncio.IncompleteReadError, ConnectionError):
            for queue in self._streams.values():
                await queue.put(None)

    async def _send(self, message: dict[str, object]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.stdin.is_closing():
            return
        process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
        await process.stdin.drain()

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        self._next_id += 1
        speech_id = self._next_id
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._streams[speech_id] = queue
        message: dict[str, object] = {"say": speech_id, "text": text}
        if self._rate is not None:
            message["rate"] = self._rate
        await self._send(message)
        finished = False
        try:
            while (chunk := await queue.get()) is not None:
                yield chunk
            finished = True
        finally:
            self._streams.pop(speech_id, None)
            if not finished:
                await self._send({"cancel": True})

    async def aclose(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.stdin is not None:
            process.stdin.close()
        if self._reader is not None:
            self._reader.cancel()
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
