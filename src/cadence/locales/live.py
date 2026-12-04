"""What a speech-to-speech front (``cadence.local.gemini_live``) tells the model and the user.

One ``LiveCopy`` per language and product. ``voice_tr.COPY`` is Dot's Turkish one, ``voice_en.COPY``
a neutral English start; a project makes its own with ``dataclasses.replace(voice_en.COPY,
persona=..., tool_name=..., ...)``, so no product phrase has to live in the bridge or in the
browser client (REVIEW.md rule 2).
"""

from __future__ import annotations

import functools
import re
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

    def as_message(self) -> dict[str, Any]:
        return asdict(self)

    def calls_someone_else(self, text: str) -> bool:
        """The line opens by calling someone else (``calls_other``) and never names the
        assistant: it is not for the assistant. The page's own rule, read on the server."""
        if not self.calls_other:
            return False
        line = text.strip()
        if self.locale.startswith("tr"):  # Turkish dotted and dotless i
            line = line.replace("I", "ı").replace("İ", "i")
        line = re.sub(r"^\W+", "", line.lower())
        if any(name in re.findall(r"\w+", line) for name in self.names):
            return False
        return _python_pattern(self.calls_other).search(line) is not None


@functools.lru_cache(maxsize=8)
def _python_pattern(javascript: str) -> re.Pattern[str]:
    """The client's JavaScript pattern for Python's ``re``: ``\\p{L}`` (a letter) has no
    equivalent there, ``[^\\W\\d_]`` is the same set."""
    return re.compile(javascript.replace("\\p{L}", "[^\\W\\d_]"))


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
    # The demo's fake lookup (``cadence-voice --gemini --demo-work``): the progress lines it says
    # on the way and the made-up result it hands back. Empty: the copy has no demo.
    demo_status: tuple[str, ...] = ()
    demo_result: str = ""

    def __post_init__(self) -> None:
        for field, placeholder in (
            ("work_started", "{request}"),
            ("work_status", "{status}"),
            ("heard_note", "{heard}"),
        ):
            if placeholder not in getattr(self, field):
                raise ValueError(f"LiveCopy.{field} must contain {placeholder}")
        if not self.tool_name.isidentifier():
            raise ValueError("LiveCopy.tool_name must be a plain identifier")
        if len(self.work_waiting) == 1:
            raise ValueError("LiveCopy.work_waiting needs two lines at least, or none")
