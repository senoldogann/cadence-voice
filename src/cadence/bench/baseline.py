"""The bench's baseline: the same Gemini Live model with none of Cadence around it.

What "Cadence off" means, so the difference in the scorecard is Cadence's alone:

- Google's own turn detection with its default settings (no ``realtimeInputConfig``);
- no speech gate: every microphone frame goes to Google, coughs and clicks too;
- no listening sounds (the page is never told to load any) and no ``resume`` after a "hı hı";
- a stock persona: no system instruction at all, and no rule that drops an answer to a line
  calling someone else ("Oğlum, ...");
- the same tool, answered when the work is done, with no progress lines and no context note
  after an interruption.

It keeps what any bridge to a page must do: play the audio, and go quiet when Google says the
user cut in. ``working`` messages still mark the tool's run, only for the bench's page to time it.

One guard of Cadence's bridge stays, inherited from ``GeminiLiveConversation._handle``: a second
tool call while one runs is answered silently (``work_busy``) rather than starting another task.
It can only help this arm (no doubled lookup, no second wait), so the comparison stays fair to it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..local import protocol
from ..local.gemini_live import GeminiLiveConversation, work_tool

log = logging.getLogger("cadence.bench")


class BareGeminiLive(GeminiLiveConversation):
    """``GeminiLiveConversation`` with Cadence taken out (see the module's docstring)."""

    QUIET_FOR_OTHERS = False  # no addressee rule: the model alone decides whom a line is for

    def _setup(self) -> dict[str, Any]:
        generation: dict[str, Any] = {"responseModalities": ["AUDIO"]}
        if self._voice:
            generation["speechConfig"] = {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self._voice}},
                "languageCode": self._copy.language_code,
            }
        setup: dict[str, Any] = {
            "model": f"models/{self._model}",
            "generationConfig": generation,
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
            "sessionResumption": {"handle": self._resume} if self._resume else {},
        }
        if self._work is not None:
            setup["tools"] = [{"functionDeclarations": [work_tool(self._copy)]}]
        return {"setup": setup}

    async def start(self) -> None:
        await self._connect()
        await self._send_text(protocol.turns(own=False))
        await self._send_text(protocol.state("listening"))

    async def feed_mic(self, pcm: bytes) -> None:
        if self._ws is None or self._ws.closed:
            return
        await self._send_audio([pcm])

    async def _run_tool(self, call: dict[str, Any]) -> None:
        request = str(call.get("args", {}).get("request", ""))
        session = self._session
        await self._send_text(protocol.working(on=True))
        try:
            if self._work is None:
                raise RuntimeError("no work is wired")
            answer = await self._work(request, None)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.warning("work failed: %s", type(error).__name__)
            answer = self._copy.work_failed
        finally:
            await self._send_text(protocol.working(on=False))
        await self._tool_response(call, session, {"result": answer})
