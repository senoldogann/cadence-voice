"""Does the voice jump in when the user pauses mid-sentence? Now a cadence-bench scene.

    nice -n 19 .venv/bin/python local/probe_midpause.py [--pause 600|1000] [--rounds 3]

Runs the ``<lang>-midpause-<pause>`` scenes of ``cadence-bench`` (src/cadence/bench), Cadence on
and off. The measurements of 2026-12-03 in docs/LOCAL_VOICE.md used the earlier one-off version
of this script (git history); the scene is the same idea: a cut-in is agent audio arriving
before the sentence's last frame went out.
"""

from __future__ import annotations

import argparse
import sys

from cadence.bench.cli import main as bench


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pause", type=int, choices=[600, 1000], default=1000)
    parser.add_argument("--lang", default="tr")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    return bench(["--only", f"{args.lang}-midpause-{args.pause}", "--reps", str(args.rounds)])


if __name__ == "__main__":
    sys.exit(main())
