"""Record a live session as JSONL so it can be replayed offline.

Each line is ``{"event": {...}, "actions": [...]}``. ``load_events`` turns such a file back
into the event stream, and ``cadence-eval --replay`` runs it through the core again. A
production conversation that went wrong becomes a regression scenario in one step.

Privacy: the file contains the user's transcripts. Keep it off by default, store it with the
same care as any call recording, and obtain consent where the law requires it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .actions import Action, action_to_dict
from .events import Event, event_from_dict, event_to_dict


class SessionRecorder:
    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("a", encoding="utf-8")

    def __call__(self, event: Event, actions: list[Action]) -> None:
        """Usable directly as a ``TurnCoordinator`` observer."""
        row = {"event": event_to_dict(event), "actions": [action_to_dict(a) for a in actions]}
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def load_events(path: str | Path) -> list[Event]:
    events: list[Event] = []
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                events.append(event_from_dict(json.loads(line)["event"]))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: not a recorded event ({exc})") from exc
    return events
