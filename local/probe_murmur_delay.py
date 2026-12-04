"""How long the model's own audio waits behind the page's work murmur, on the simulated page.

    GEMINI_API_KEY=... nice -n 19 .venv/bin/python local/probe_murmur_delay.py \\
        --lang tr --only tr-work --reps 3 --arms on --port 8795 --out /tmp/murmur

The bench scores the longest silence heard during a task, and a murmur counts as sound there;
what it does not show is a "hmm" queued just before the model's own progress line, which then
waits until the clip ends. This wraps ``cadence.bench.heard.HeardPlayer`` (the bench's replay of
the page's player) so that, for each murmur, the first agent audio that arrives while the murmur
is still queued notes how much murmur is ahead of it, then runs ``cadence-bench`` with the given
arguments. Prints the delays in ms, one per murmur that had agent audio behind it. Simulated,
like the bench's murmur row: the page's constants are read from ``cadence-voice.js``.
"""

from __future__ import annotations

import sys

from cadence.bench import cli
from cadence.bench.heard import HeardPlayer

SPEAKER_RATE = 24_000
DELAYS_MS: list[float] = []
_PENDING: dict[int, bool] = {}  # player id -> a murmur was queued and nothing waited on it yet
_AUDIO = HeardPlayer.audio


def _audio(self: HeardPlayer, pcm: bytes, now: float, source: str = "agent") -> None:
    if source == "murmur":
        _PENDING[id(self)] = True
    elif source == "agent" and _PENDING.get(id(self)):
        ahead = sum(len(segment.pcm) for segment in self.queue if segment.source == "murmur") // 2
        if ahead:
            DELAYS_MS.append(ahead / SPEAKER_RATE * 1000)
            _PENDING[id(self)] = False
    _AUDIO(self, pcm, now, source)


def main() -> int:
    HeardPlayer.audio = _audio  # type: ignore[method-assign]
    code = cli.main(sys.argv[1:])
    print("agent audio held behind a murmur (ms):", [round(ms) for ms in DELAYS_MS])
    return code


if __name__ == "__main__":
    sys.exit(main())
