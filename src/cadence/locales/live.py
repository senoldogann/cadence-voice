"""What a speech-to-speech front (``cadence.local.gemini_live``) tells the model and the user.

One ``LiveCopy`` per language and product. ``voice_tr.COPY`` is Dot's Turkish one, ``voice_en.COPY``
a neutral English start; a project makes its own with ``dataclasses.replace(voice_en.COPY,
persona=..., tool_name=..., ...)``, so no product phrase has to live in the bridge or in the
browser client (REVIEW.md rule 2).
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Listening:
    """The words the browser client weighs before a listening sound ("hı hı", "hmm").

    Sent to the page when a session starts (``protocol.listening``); the client holds no
    language of its own. Patterns are JavaScript regular expressions, used with the ``u`` flag on
    the lower-cased line (``locale`` lower-cases it).
    """

    locale: str  # BCP-47 for toLocaleLowerCase ("tr": İ -> i, I -> ı)
    names: tuple[str, ...]  # what the user calls the assistant ("dot"); naming it is talking to it
    # A line that opens by calling someone else ("oğlum, ...") gets no listening sound.
    calls_other: str
    question_words: tuple[str, ...]  # one of these among the last four words: a question
    question_suffix: str  # a whole last word that marks a question (Turkish "mi", "mısın")
    # The server's stricter rule (Python ``re`` syntax plus ``\\p{L}``): a line that opens with
    # one of these, asks no question and never names the assistant is surely for another person,
    # and the bridge drops the model's answer to it. Only words that call someone unmistakably
    # ("oğlum", "anne"); words people also say to an assistant ("abi", "canım") stay out, and
    # the model decides on them. Empty: the server drops nothing.
    addresses_other: str = ""
    # The server's own rules (Python ``re``, ``\\p{L}`` allowed), each matched against the whole
    # lower-cased line once the assistant's name is taken off its front. Empty: the rule is off.
    stop_request: str = ""  # a standalone request for silence: the answer is dropped
    pause_request: str = ""  # "wait a second": the answer is held until the user goes on
    resume_request: str = ""  # "go on": a held answer resumes where it was
    # One to three of these words alone, while the answer plays, leave it playing ("yeah").
    continuers: tuple[str, ...] = ()
    # A short fragment that may still belong to an exchange with someone in the room.
    room_followup_pattern: str = ""
    # A concrete request to a person in the room ("pass me the salt"), searched in the line.
    physical_request: str = ""
    # Words that make a request quoted speech ("how do you say ..."), so it is a question.
    reported_speech: str = ""

    def as_message(self) -> dict[str, Any]:
        """What the page weighs its listening sounds with; the server's rules stay here."""
        fields = ("locale", "names", "calls_other", "question_words", "question_suffix")
        return {name: value for name, value in asdict(self).items() if name in fields}

    def names_assistant(self, text: str) -> bool:
        words = re.findall(r"\w+", self._lower(text))
        return any(self._lower(name) in words for name in self.names)

    def withhold_ack(self, text: str) -> bool:
        """A listening sound needs less evidence to suppress than an answer."""
        return bool(
            self.calls_other
            and _python_pattern(self.calls_other).search(self._lower(text))
            and not self.names_assistant(text)
        )

    def is_continuer(self, text: str) -> bool:
        """A brief affirmative during playback leaves the current answer intact."""
        words = re.findall(r"\w+(?:[-']\w+)*", self._lower(text))
        return 1 <= len(words) <= 3 and all(word in self.continuers for word in words)

    def _command(self, text: str) -> str:
        line = self._lower(text)
        for name in self.names:
            line = re.sub(rf"^{re.escape(self._lower(name))}\W+", "", line)
        return line

    def requests_pause(self, text: str) -> bool:
        return _whole(self.pause_request, self._command(text))

    def requests_resume(self, text: str) -> bool:
        return _whole(self.resume_request, self._command(text))

    def requests_silence(self, text: str) -> bool:
        """A standalone stop or wait command needs no spoken acknowledgement."""
        return self.requests_pause(text) or _whole(self.stop_request, self._command(text))

    def stay_silent(self, text: str) -> bool:
        """Do not generate an audible answer to an aside or a request for quiet."""
        return (
            self.requests_silence(text) or self.calls_someone_else(text) or self.room_request(text)
        )

    def room_followup(self, text: str) -> bool:
        """A fragment that may belong to a recent exchange with somebody in the room."""
        return not self.names_assistant(text) and _whole(
            self.room_followup_pattern, self._lower(text)
        )

    def room_request(self, text: str) -> bool:
        """A concrete physical request can be a question, even without punctuation."""
        line = self._lower(text)
        return bool(
            self.physical_request
            and _python_pattern(self.physical_request).search(line)
            and not self._reported(line)
            and not self.names_assistant(text)
        )

    def calls_someone_else(self, text: str) -> bool:
        """The line is surely for someone else (``addresses_other``, no question, the assistant
        not named). Stricter than the page's ``calls_other``, which only holds back a "hı hı"."""
        if not self.addresses_other:
            return False
        line = self._lower(text)
        if self.names_assistant(line) or self._reported(line):
            return False
        if _python_pattern(self.addresses_other).search(line) is None:
            return False
        return not self.asks(line)

    def asks(self, text: str) -> bool:
        """The line ends as a question: the page's ``isQuestion`` (a "?", a question word or a
        question suffix among the last four words)."""
        words = self._lower(text).split()[-4:]
        if any("?" in word for word in words):
            return True
        suffix = _python_pattern(self.question_suffix) if self.question_suffix else None
        for word in words:
            bare = re.sub(r"[^\w']|[\d_]", "", word)
            if bare in self.question_words or (suffix is not None and suffix.search(bare)):
                return True
        return False

    def _reported(self, line: str) -> bool:
        return bool(self.reported_speech and _python_pattern(self.reported_speech).search(line))

    def _lower(self, text: str) -> str:
        line = text.strip()
        if self.locale.startswith("tr"):  # Turkish dotted and dotless i
            line = line.replace("I", "ı").replace("İ", "i")
        return re.sub(r"^\W+", "", line.lower())


def _capitalised(word: str, locale: str) -> str:
    """The first letter upper-cased, the Turkish way for a Turkish locale ("irem" -> "İrem")."""
    first = word[:1]
    if locale.startswith("tr") and first in ("i", "ı"):
        first = "İ" if first == "i" else "I"
    return first.upper() + word[1:]


def _whole(pattern: str, line: str) -> bool:
    """The whole line matches ``pattern``; an empty pattern matches nothing (the rule is off)."""
    return bool(pattern and _python_pattern(pattern).fullmatch(line))


@functools.lru_cache(maxsize=32)
def _python_pattern(javascript: str) -> re.Pattern[str]:
    """The client's JavaScript pattern for Python's ``re``: ``\\p{L}`` (a letter) has no
    equivalent there, ``[^\\W\\d_]`` is the same set."""
    return re.compile(javascript.replace("\\p{L}", "[^\\W\\d_]"))


@dataclass(frozen=True, slots=True)
class LocalCopy:
    """What the small model on the device (``cadence.local.mlx_brain``) is told, per language.

    A 4B model needs a much shorter persona than Gemini Live's ``LiveCopy.persona``, and it must
    stay below the brain's idle compaction threshold with room for recent exchanges.
    """

    persona: str  # the system prompt, read once into the model's cache
    warmup: str  # a first user line read at startup, so the first real turn is not the slowest
    note: str  # wraps notes to the model that are not to be spoken; ``{notes}`` is replaced
    # Answers that need no model (Turkish duration arithmetic): the text, or ``None``.
    exact_answer: Callable[[str], str | None] | None
    # The short sounds that may open an answer while it is being made ("hmm"); only ones that
    # cannot be wrong before any answer ("evet" before "how are you?" was).
    openers: tuple[str, ...]

    def with_notes(self, user_text: str, notes: Sequence[str]) -> str:
        """The user's turn as the model reads it, with the notes after it."""
        if not notes:
            return user_text
        return f"{user_text}\n\n{self.note.format(notes=' '.join(notes))}"

    def __post_init__(self) -> None:
        if "{notes}" not in self.note:
            raise ValueError("LocalCopy.note must contain {notes}")
        if not self.persona.strip() or not self.warmup.strip():
            raise ValueError("LocalCopy.persona and LocalCopy.warmup must not be empty")
        if not self.openers:
            raise ValueError("LocalCopy.openers needs one sound at least")


NO_LISTENING_RULES = Listening(
    locale="en", names=(), calls_other="", question_words=(), question_suffix=""
)


@dataclass(frozen=True, slots=True)
class LiveCopy:
    language_code: str  # BCP-47, the voice's language ("tr-TR")
    persona: str  # the system instruction: who the assistant is and how it talks
    # The one tool the model may call to hand real work to the host (calendar, mail, a database).
    tool_name: str
    tool_description: str
    tool_request: str  # what the tool's single ``request`` argument holds
    work_failed: str  # the tool result when the host's work raised
    work_busy: str  # the tool result when the model asks again while the work runs
    work_started: str  # first progress line, ``{request}`` is the task
    work_status: str  # later progress lines, ``{status}`` is the host's own line
    heard_note: str  # after a cut-in: ``{heard}`` is what the user actually heard
    unreachable: str  # shown to the user when the model cannot be reached
    listening: Listening = NO_LISTENING_RULES
    # Added to the persona when the host gives no ``work``: the tool is not declared then, so the
    # model must not promise to look things up.
    no_work: str = ""
    # Progress lines with no news, for a long task whose host says nothing new for a while: the
    # model says one in its own words. They rotate, so the same one never comes twice in a row
    # (two at least, or none: then the model only speaks the host's own status lines).
    work_waiting: tuple[str, ...] = ()
    # The tool result (silent) for a call the model made while the user was still talking, on
    # half a sentence: no work starts; the model may call again for the whole request.
    work_too_soon: str = (
        "Not started: the user had not finished speaking. Listen to the whole request and call "
        "again if it still needs the tool."
    )
    # The demo's fake lookup (``cadence-voice --gemini --demo-work``): the progress lines it says
    # on the way and the made-up result it hands back. Empty: the copy has no demo.
    demo_status: tuple[str, ...] = ()
    demo_result: str = ""
    # The addressee judge's instruction (``cadence.local.addressee``): a line that opens with one
    # word and a comma ("Emir, gel bak, ...") is shown to a fast text model with the last few
    # lines, which answers whether it is for the assistant or for someone else in the room; the
    # bridge drops the answer to the latter. Empty: no judge for this copy, nothing dropped.
    # ``{name}`` in it becomes the assistant's names from ``listening.names`` ("Dot"), so a host
    # that renames the assistant gets a true prompt (``judge_prompt``).
    addressee_prompt: str = ""
    # The judge's user turn (``judge_turn``): ``{context}`` is the conversation's last lines,
    # one per line as "label: text" with ``addressee_labels`` for the user's and the
    # assistant's (``addressee_no_context`` when there are none yet); ``{line}`` is the new line.
    addressee_frame: str = (
        "Conversation so far, oldest first:\n{context}\n\n"
        'New line from the user (speech transcript): "{line}"'
    )
    addressee_no_context: str = "(nothing yet)"
    addressee_labels: tuple[str, str] = ("user", "assistant")
    # Said for ``{name}`` when ``listening.names`` is empty, and between two names.
    addressee_unnamed: str = "the assistant"
    addressee_or: str = " or "
    # What the small model on the device is told (``VoiceAgent.local``). ``None``: this copy has
    # no local persona, and the local engine refuses it rather than speak with another one.
    local: LocalCopy | None = None

    @property
    def judge_prompt(self) -> str:
        """``addressee_prompt`` with ``{name}`` filled in: the names quoted and capitalised
        ("Dot", "Dot" or "Aria")."""
        locale = self.listening.locale
        names = [f'"{_capitalised(name, locale)}"' for name in self.listening.names if name]
        called = self.addressee_or.join(names) or self.addressee_unnamed
        return self.addressee_prompt.replace("{name}", called)

    def judge_turn(self, context: Sequence[tuple[str, str]], line: str) -> str:
        """The judge's user turn: ``context`` as (``"user"`` or ``"assistant"``, text) pairs,
        oldest first, and the new line."""
        labels = dict(zip(("user", "assistant"), self.addressee_labels, strict=True))
        lines = "\n".join(f"{labels.get(who, who)}: {text}" for who, text in context)
        return self.addressee_frame.format(
            context=lines or self.addressee_no_context, line=line.strip()
        )

    def __post_init__(self) -> None:
        for field, placeholder in (
            ("work_started", "{request}"),
            ("work_status", "{status}"),
            ("heard_note", "{heard}"),
            ("addressee_frame", "{context}"),
            ("addressee_frame", "{line}"),
        ):
            if placeholder not in getattr(self, field):
                raise ValueError(f"LiveCopy.{field} must contain {placeholder}")
        if not self.tool_name.isidentifier():
            raise ValueError("LiveCopy.tool_name must be a plain identifier")
        if len(self.work_waiting) == 1:
            raise ValueError("LiveCopy.work_waiting needs two lines at least, or none")
