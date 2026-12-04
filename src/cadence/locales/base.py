"""The language-specific half of conversation behavior.

A ``Locale`` carries everything that changes between languages: the phrases, the persona
prompt, every instruction and tool description that reaches the model, and the small lexicons
that tell a question from a statement or bad news from good news. Adding a language means adding
one file that builds a ``Locale`` (see ``docs/ADDING_A_LANGUAGE.md``). No language-specific
string lives anywhere else in the code base.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ..markers import MarkerFunction
from ..pace import Pace

_TOKEN = re.compile(r"[\w'’]+")
_CLAUSE_BREAK = re.compile(r"[,;:.!?…]+")  # a negation never reaches across one of these


@dataclass(frozen=True, slots=True, eq=False)
class Locale:
    code: str  # ISO 639-1 language code, also sent to STT and TTS
    name: str

    # --- what the agent says and what the model is told ---
    markers: Mapping[MarkerFunction, tuple[str, ...]]
    persona: str
    greeting_instruction: str
    resume_instruction: str  # must contain "{text}"
    takeover_instruction: str
    bot_tool_description: str  # the model's description of the ask_bot tool
    bot_unavailable_instruction: str  # tool result when the bot system cannot be reached
    probe_phrase: str  # spoken by ``cadence doctor --live`` to test text-to-speech and back
    pace_hints: Mapping[Pace, str]

    # --- how the agent reads the user ---
    pace_fast_wps: float
    pace_slow_wps: float
    question_words: frozenset[str] = frozenset()  # whole tokens that make a clause a question
    question_phrases: tuple[str, ...] = ()  # multi-word question openers, matched as whole words
    question_particles: frozenset[str] = frozenset()  # among the last two tokens
    question_starters: frozenset[str] = frozenset()  # as the first token
    question_starter_exceptions: frozenset[str] = frozenset()  # starter + these = exclamation
    negative_stems: tuple[str, ...] = ()  # token prefixes that signal bad news
    negative_words: frozenset[str] = frozenset()  # whole tokens that signal bad news
    positive_stems: tuple[str, ...] = ()
    positive_words: frozenset[str] = frozenset()
    negators: frozenset[str] = frozenset()  # "not", "değil": cancel a cue they sit next to
    negator_endings: tuple[str, ...] = ()  # endings of negating neighbours ("n't")
    privative_endings: tuple[str, ...] = ()  # cue + ending negates it ("sorun" + "suz")
    # Where a negator may stand relative to its cue, in tokens. English negates *before* the
    # cue ("not tired"), Turkish *after* it ("yorgun değil", "sorun yok").
    negation_before: int = 3
    negation_after: int = 0
    acknowledgements: frozenset[str] = frozenset()  # tokens of a pure "yes" / "okay"
    lowercase: Callable[[str], str] = str.lower

    def __post_init__(self) -> None:
        missing = [f.value for f in MarkerFunction if not self.markers.get(f)]
        if missing:
            raise ValueError(f"locale {self.code!r} lacks phrases for: {missing}")
        absent = [p.value for p in Pace if p not in self.pace_hints]
        if absent:
            raise ValueError(f"locale {self.code!r} lacks pace hints for: {absent}")
        if "{text}" not in self.resume_instruction:
            raise ValueError(f"locale {self.code!r}: resume_instruction needs a {{text}} slot")
        if self.negation_before < 0 or self.negation_after < 0:
            raise ValueError(f"locale {self.code!r}: negation windows must not be negative")
        for field_name in (
            "bot_tool_description",
            "bot_unavailable_instruction",
            "persona",
            "probe_phrase",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"locale {self.code!r}: {field_name} must not be empty")

    # --- text analysis -------------------------------------------------------

    def tokens(self, text: str) -> list[str]:
        return _TOKEN.findall(self.lowercase(text))

    def is_question(self, text: str) -> bool:
        if text.strip().endswith("?"):
            return True
        tokens = self.tokens(text)
        if not tokens:
            return False
        if tokens[0] in self.question_starters and not (
            len(tokens) > 1 and tokens[1] in self.question_starter_exceptions
        ):
            return True
        if any(t in self.question_particles for t in tokens[-2:]):
            return True
        if any(t in self.question_words for t in tokens):
            return True
        joined = " ".join(tokens)
        return any(
            re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", joined)
            for phrase in self.question_phrases
        )

    def is_acknowledgement(self, text: str) -> bool:
        tokens = self.tokens(text)
        return bool(tokens) and all(t in self.acknowledgements for t in tokens)

    def has_negative_cue(self, text: str) -> bool:
        return self._has_cue(text, self.negative_stems, self.negative_words)

    def has_positive_cue(self, text: str) -> bool:
        return "!" in text or self._has_cue(text, self.positive_stems, self.positive_words)

    def _has_cue(self, text: str, stems: tuple[str, ...], words: frozenset[str]) -> bool:
        """A cue counts unless a nearby negation cancels it ("kötü değil", "no problem").

        Each clause is read on its own, so "I'm not happy, I'm upset" still contains a cue.
        """
        for clause in _CLAUSE_BREAK.split(text):
            tokens = self.tokens(clause)
            for index, token in enumerate(tokens):
                if (token in words or token.startswith(stems)) and not self._negated(tokens, index):
                    return True
        return False

    def _negated(self, tokens: list[str], index: int) -> bool:
        if self.privative_endings and tokens[index].endswith(self.privative_endings):
            return True
        window = tokens[max(0, index - self.negation_before) : index + self.negation_after + 1]
        return any(
            t in self.negators or (self.negator_endings and t.endswith(self.negator_endings))
            for t in window
        )
