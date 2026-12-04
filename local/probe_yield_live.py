"""Live probe of yielding: a backchannel under the voice must pause and resume it, a real
interruption must stop it. Now cadence-bench scenes.

    .venv/bin/python local/probe_yield_live.py [--rounds 3] [--lang tr]

Runs the ``<lang>-yield-*`` and ``<lang>-barge-in`` scenes of ``cadence-bench`` (its virtual page,
``cadence.bench.page.FakePage``, plays Dot's audio at real speed, pauses on the gate and sends the
page's playback reports, as this probe's own page did), Cadence on and off. The 2026-12-04
measurements in docs/LOCAL_VOICE.md used the earlier one-off version (git history).
"""

from __future__ import annotations

import argparse
import sys

from cadence.bench.cli import main as bench
from cadence.bench.manifest import load_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--lang", default="tr")
    args = parser.parse_args()
    scenes = [
        scene.id
        for scene in load_manifest().select(languages=(args.lang,))
        if scene.kind in ("yield", "barge_in")
    ]
    only = [part for scene in scenes for part in ("--only", scene)]
    return bench([*only, "--reps", str(args.rounds)])


if __name__ == "__main__":
    sys.exit(main())
