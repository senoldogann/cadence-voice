"""The Gemini key for the one-command demo: from the environment or ``.env``, else asked for.

A newcomer runs ``uvx ... cadence-voice --gemini --open`` with no ``.env``; failing on a missing
key would end the demo before it starts, so the key is asked for once, hidden, and kept only in
this process's environment (never written anywhere).
"""

from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable, MutableMapping
from typing import TextIO

KEY_NAME = "GEMINI_API_KEY"
KEY_PAGE = "https://aistudio.google.com/apikey"


def ensure_gemini_key(
    environ: MutableMapping[str, str] | None = None,
    *,
    ask: Callable[[str], str] = getpass.getpass,
    interactive: Callable[[], bool] = sys.stdin.isatty,
    out: TextIO | None = None,
) -> str:
    """The key, asking for it on a terminal when the environment has none. Without a terminal
    (a service, CI) a missing key stops the program with a message saying where to get one."""
    env = os.environ if environ is None else environ
    stream = sys.stderr if out is None else out
    key = env.get(KEY_NAME, "").strip()
    if key:
        return key
    if not interactive():
        raise SystemExit(f"{KEY_NAME} is not set. Get a free key at {KEY_PAGE} and export it.")
    print(
        f"{KEY_NAME} is not set. A free key (a project without billing) is at {KEY_PAGE}.\n"
        "It stays in this process only; the microphone audio goes to Google.",
        file=stream,
    )
    try:
        key = ask("Gemini API key (hidden): ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    if not key:
        raise SystemExit("No key given; nothing started.")
    env[KEY_NAME] = key
    return key
