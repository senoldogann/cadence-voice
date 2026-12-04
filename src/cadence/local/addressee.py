"""Whom is a line for: the assistant, or someone else in the room? One quick text-model call.

Why: Gemini Live sometimes answers a line the user says to another person by name ("Emir, gel
bak, sen de makarna ister misin?"). Neither a capital and a comma nor a list of words can tell a
name from an opener: the transcription capitalises every sentence start ("Anladım, peki ...")
and Turkish names are often words (Emir, Deniz, Umut, Barış). Measured and rejected on
2026-12-04 (docs/EVALUATION.md, "A call by name: tried and rejected").

So the bridge asks a fast text model, and only for the few lines that could be a call by name:
:func:`opener` is the cheap prefilter (one word and a comma first, not the assistant's name or a
sound-alike of it), and :class:`GeminiAddresseeJudge` makes one ``generateContent`` call with the
last few lines of the conversation. A verdict that is late, failed or rate-limited is no verdict:
the bridge never drops an answer without one (``gemini_live.GeminiLiveConversation``).

Opt-in (``VoiceAgent(addressee_judge=True)`` or ``CADENCE_ADDRESSEE_JUDGE=on``): measured on
the free tier it was right on every verdict but almost always too late to drop the answer, and
the model with the persona alone answered no side talk on the bench (docs/EVALUATION.md).

Free tier: the same ``GEMINI_API_KEY`` as the voice; each prefiltered line costs one request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import aiohttp

from ..locales.live import LiveCopy

log = logging.getLogger("cadence.local")

#: Google's fastest free-tier text model on 2026-12-04: "a low-latency, cost-effective
#: multimodal model ... for subagent tasks", free of charge on the free tier
#: (https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite). Measured from this
#: machine the same day: 460 to 1030 ms a call; gemini-3.1-flash-lite 560 to 1930 ms.
JUDGE_MODEL = os.environ.get("CADENCE_ADDRESSEE_MODEL", "gemini-3.5-flash-lite")
JUDGE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT_S = 3.0  # a verdict later than this is of no use: the answer is playing by then
#: After a 429 no call is made for this long: the free tier's per-minute quota needs a rest,
#: and every line in the meantime is answered as if there were no judge.
RATE_LIMIT_REST_S = 60.0
CONTEXT_LINES = 4  # the conversation's last lines the judge sees, oldest first

Addressee = Literal["assistant", "other"]


@dataclass(frozen=True, slots=True)
class Verdict:
    """``to`` is None when there is no verdict (``reason`` says why: ``timeout``,
    ``rate_limited``, ``error``, ``resting``); the bridge drops nothing then."""

    to: Addressee | None
    ms: float
    reason: str = "ok"


class AddresseeJudge(Protocol):
    async def judge(self, context: Sequence[tuple[str, str]], line: str) -> Verdict: ...

    async def aclose(self) -> None: ...


_OPENER = re.compile(r"\W*([^\W\d_]+)\s*,")

# Consonants by how they sound, vowels left out: a name misheard keeps its shape ("Dot" and
# "Bat" both "pp"; Gemini's transcription wrote "Dot, bana ..." as "Bat, bana ...").
_SOUNDS = {
    **dict.fromkeys("bpdtgkcqç", "p"),
    **dict.fromkeys("fvszşjhx", "f"),
    **dict.fromkeys("mn", "n"),
    **dict.fromkeys("lr", "l"),
}


def sounds_like(word: str, name: str) -> bool:
    """``word`` may be ``name`` misheard (both lower-case): as long, give or take a letter,
    with the same kinds of consonants in the same order."""

    def shape(text: str) -> str:
        return "".join(_SOUNDS.get(letter, "") for letter in text)

    return abs(len(word) - len(name)) <= 1 and shape(word) == shape(name)


def opener(line: str, names: Sequence[str], locale: str = "en") -> str | None:
    """The prefilter: the word that opens ``line`` before a comma ("Emir" in "Emir, gel bak"),
    or None when the line does not open so, or the word is the assistant's name or sounds like
    it. Capitals are ignored: the transcription capitalises every sentence start."""
    match = _OPENER.match(line.strip())
    if match is None:
        return None
    word = match.group(1)
    said = word.replace("I", "ı").replace("İ", "i") if locale.startswith("tr") else word
    said = said.lower()
    if any(said == name or sounds_like(said, name) for name in names):
        return None
    return word


def words_after_opener(line: str) -> int:
    """How many words the line has after its opening word: the judge waits for a few."""
    return max(0, len(line.split()) - 1)


_WORD = re.compile(r"[^\W\d_]+")
# A word that opens a sentence (the line's start, or after . ! ?) and is followed by a comma:
# the shape of a call ("..., bekle. Dot, saat kaç?").
_SENTENCE_CALL = re.compile(r"(?:^|[.!?…])\W*?([^\W\d_]+)\s*,")


def names_assistant(line: str, names: Sequence[str], locale: str = "en") -> bool:
    """The line names the assistant somewhere: one of ``names`` as a word anywhere, or a
    sound-alike of one (:func:`sounds_like`) where a call stands, at a sentence's start before a
    comma. A sound-alike anywhere would be too wide: "bak" and "gibi" have the shape of "dot".
    "Emir, bir saniye bekle. Dot, saat kaç?" names it, so no verdict on it drops the answer."""
    said = line.replace("I", "ı").replace("İ", "i") if locale.startswith("tr") else line
    said = said.lower()
    if any(word in names for word in _WORD.findall(said)):
        return True
    return any(sounds_like(word, name) for word in _SENTENCE_CALL.findall(said) for name in names)


def judge_request(prompt: str, user_turn: str) -> dict[str, Any]:
    """The ``generateContent`` body: the locale's prompt as the system instruction, the turn
    (``LiveCopy.judge_turn``: the last lines and the new one) as the user's, a JSON answer
    constrained to two values."""
    return {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_turn}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 32,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {"to": {"type": "STRING", "enum": ["assistant", "other"]}},
                "required": ["to"],
            },
            # reasoning tokens come before the answer: every one is latency here
            "thinkingConfig": {"thinkingLevel": "minimal"},
        },
    }


def parse_verdict(body: dict[str, Any]) -> Addressee | None:
    """``"assistant"`` or ``"other"`` from a ``generateContent`` reply, None if it holds
    neither."""
    try:
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        answer = json.loads(text).get("to")
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None
    return answer if answer in ("assistant", "other") else None


class GeminiAddresseeJudge:
    """The judge on Gemini's REST API (one aiohttp session, made on the first call)."""

    def __init__(
        self,
        copy: LiveCopy,
        api_key: str,
        *,
        model: str = JUDGE_MODEL,
        timeout_s: float = TIMEOUT_S,
    ) -> None:
        self._copy = copy
        self._prompt = copy.judge_prompt
        self._key = api_key
        self._url = JUDGE_URL.format(model=model)
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._http: aiohttp.ClientSession | None = None
        self._rest_until = 0.0
        self.calls = 0  # requests sent (the free-tier quota counts these)
        self.rate_limited = 0

    async def judge(self, context: Sequence[tuple[str, str]], line: str) -> Verdict:
        began = time.monotonic()
        if began < self._rest_until:
            return Verdict(None, 0.0, "resting")
        if self._http is None:
            self._http = aiohttp.ClientSession()
        self.calls += 1
        turn = self._copy.judge_turn(context[-CONTEXT_LINES:], line)
        body = judge_request(self._prompt, turn)
        # the key goes in a header, never in the URL (aiohttp puts URLs in its errors)
        headers = {"x-goog-api-key": self._key}
        try:
            async with self._http.post(
                self._url, json=body, headers=headers, timeout=self._timeout
            ) as response:
                if response.status == 429:
                    self.rate_limited += 1
                    self._rest_until = time.monotonic() + RATE_LIMIT_REST_S
                    return Verdict(None, _ms(began), "rate_limited")
                if response.status != 200:
                    return Verdict(None, _ms(began), f"http_{response.status}")
                answer = parse_verdict(await response.json())
        except TimeoutError:
            return Verdict(None, _ms(began), "timeout")
        except (aiohttp.ClientError, ValueError) as error:
            return Verdict(None, _ms(began), type(error).__name__)
        return Verdict(answer, _ms(began), "ok" if answer else "unreadable")

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.close()
            self._http = None


def _ms(began: float) -> float:
    return (time.monotonic() - began) * 1000


def enabled() -> bool:
    """The judge is opt-in: ``CADENCE_ADDRESSEE_JUDGE=on`` (or 1, yes, true) turns it on; unset
    or anything else leaves it off. Measured on the free tier it was right on every verdict but
    almost always too late to drop the answer, while it sends lines of the conversation as text
    to a second Google model (docs/EVALUATION.md)."""
    flag = os.environ.get("CADENCE_ADDRESSEE_JUDGE", "off").strip().lower()
    return flag in ("on", "1", "yes", "true")


def make_judge(copy: LiveCopy, api_key: str | None = None) -> GeminiAddresseeJudge | None:
    """The judge for a copy with an ``addressee_prompt``, or None: no prompt (the locale has
    none) or no key. Whether to make one at all (opt-in) is the caller's decision."""
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not copy.addressee_prompt or not key:
        return None
    return GeminiAddresseeJudge(copy, key)


async def wait_briefly(task: asyncio.Task[Verdict], hold_s: float) -> Verdict | None:
    """The task's verdict if it comes within ``hold_s``, else None (the task goes on)."""
    if not task.done():
        await asyncio.wait({task}, timeout=hold_s)
    if not task.done() or task.cancelled():
        return None
    if task.exception() is not None:
        return None
    return task.result()
