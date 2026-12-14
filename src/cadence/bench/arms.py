"""The arms of ``cadence-bench`` and what each one can be asked.

``on``: Gemini Live with Cadence (``VoiceAgent``). ``off``: the same model bare
(``BareGeminiLive``). ``local``: the free on-device engine (``VoiceAgent.local``), no key and no
network. Pure: no I/O, so the server, the command line and the scorecard agree on one table.
"""

from __future__ import annotations

from collections.abc import Iterable

from .manifest import Scene

#: Every arm ``cadence.bench.serve`` can serve.
ARMS = ("on", "off", "local")
#: Scorecard order and column titles: off and on first, as they always were.
ARM_TITLES = {"off": "Cadence off", "on": "Cadence on", "local": "Cadence local"}
#: The arms that talk to Gemini Live and so need ``GEMINI_API_KEY``.
GEMINI_ARMS = frozenset({"on", "off"})
#: Scene kinds an arm cannot be asked, and why. The local engine has no tool handler yet, so the
#: ``work`` scenes (a spoken request that calls the canned slow task) cannot run against it.
UNMEASURED: dict[str, dict[str, str]] = {
    "local": {"work": "the on-device engine has no tool handler yet"},
}
#: Seconds a server may take to answer ``/health``. The local engine loads Gemma and the voice
#: first (and downloads about 3.4 GB on the very first run).
START_TIMEOUT_S = {"on": 90.0, "off": 90.0, "local": 900.0}


def measures(arm: str, kind: str) -> bool:
    """Whether scenes of ``kind`` ("" for a metric of no particular kind) run against ``arm``."""
    return kind not in UNMEASURED.get(arm, {})


def scenes_for(arm: str, scenes: Iterable[Scene]) -> list[Scene]:
    """The scenes ``arm`` is asked, in the order given."""
    return [scene for scene in scenes if measures(arm, scene.kind)]


def not_measured(arms: Iterable[str], scenes: Iterable[Scene]) -> dict[str, list[str]]:
    """``{arm: [scene id, ...]}`` of the selected scenes each arm is not asked."""
    chosen = list(scenes)
    skipped = {arm: [scene.id for scene in chosen if not measures(arm, scene.kind)] for arm in arms}
    return {arm: ids for arm, ids in skipped.items() if ids}


def needs_gemini_key(arms: Iterable[str], urls: dict[str, str]) -> bool:
    """Whether the bench itself must start a Gemini-backed server: an on or off arm without a
    ``--on-url`` / ``--off-url`` to use instead."""
    return any(arm in GEMINI_ARMS and arm not in urls for arm in arms)


def model_label(arms: Iterable[str], model: str) -> str:
    """The "model" a run is filed under: the Gemini model, ``local``, or both for a mixed run."""
    names = list(arms)
    uses_local = "local" in names
    uses_gemini = any(arm in GEMINI_ARMS for arm in names)
    if uses_local and uses_gemini:
        return f"{model}+local"
    return "local" if uses_local else model
