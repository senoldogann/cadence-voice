"""Cut a stream of text into pieces that can be spoken as soon as they exist.

The first piece matters most: the user hears silence until it is ready, so it is cut at the
first comma or stop after a few words. Later pieces are whole sentences, because the mouth is
faster than speech and a sentence reads better than a fragment.
"""

from __future__ import annotations

import re

_MARKUP = re.compile(r"[*_`#>]+|^\s*[-•]\s+", re.MULTILINE)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_END = ".!?…\n"
_CLAUSE = ",;:"


def clean_for_speech(text: str) -> str:
    """Markdown and list marks are noise to a voice; links are read as their label."""
    text = _LINK.sub(r"\1", text)
    return " ".join(_MARKUP.sub("", text).split())


class PieceSplitter:
    """``feed`` text as it arrives; each call returns the pieces that became complete."""

    def __init__(
        self, *, first_min_words: int = 3, first_max_words: int = 18, max_words: int = 18
    ) -> None:
        self._first_min_words = first_min_words
        self._first_max_words = first_max_words
        self._max_words = max_words
        self._buffer = ""
        self._emitted = 0

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        pieces: list[str] = []
        while (cut := self._next_cut()) is not None:
            raw, self._buffer = self._buffer[:cut], self._buffer[cut:]
            piece = clean_for_speech(raw)
            if piece and re.search(r"\w", piece):
                pieces.append(piece)
                self._emitted += 1
        return pieces

    def flush(self) -> list[str]:
        piece = clean_for_speech(self._buffer)
        self._buffer = ""
        if piece and re.search(r"\w", piece):
            self._emitted += 1
            return [piece]
        return []

    def _next_cut(self) -> int | None:
        """Index just after the first place the buffer may be cut, or ``None``."""
        buffer = self._buffer
        words = 0
        in_word = False
        for index, char in enumerate(buffer):
            if char.isspace():
                in_word = False
            elif not in_word:
                in_word = True
                words += 1
            if char in _END and self._boundary(buffer, index):
                return index + 1
            if (
                char in _CLAUSE
                and self._emitted == 0
                and words >= self._first_min_words
                and self._boundary(buffer, index)
            ):
                return index + 1
            limit = self._first_max_words if self._emitted == 0 else self._max_words
            if words >= limit and char.isspace():
                return index + 1  # no punctuation for a long while: cut at a word
        return None

    @staticmethod
    def _boundary(buffer: str, index: int) -> bool:
        """A stop is a boundary only when a space follows it: "3.5" and "Dr.Ali" stay whole."""
        if buffer[index] == "\n":
            return True
        return index + 1 < len(buffer) and buffer[index + 1].isspace()
