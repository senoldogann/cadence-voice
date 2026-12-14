"""The voice server one arm of the bench talks to, run as its own process by ``cadence-bench``.

    python -m cadence.bench.serve --arm on --lang tr --port 8790

``on``: ``VoiceAgent`` exactly as a project would run it (speech gate, Smart Turn, listening
sounds, soft hand-over, progress lines). ``off``: ``BareGeminiLive``, the same model without
Cadence. Both get the same canned slow task (the manifest's ``work``) as their tool. ``local``:
``VoiceAgent.local``, the free on-device engine (no key, no network); it takes no tool, so the
bench never plays it the work scenes (``cadence.bench.arms``).
"""

from __future__ import annotations

import argparse
import importlib
import logging

from aiohttp import web

from ..local.demo import scripted_work
from ..local.gemini_live import DEFAULT_MODEL, WorkHandler
from ..local.server import build_app
from ..locales.live import LiveCopy
from ..voice import VoiceAgent
from .arms import ARMS
from .baseline import BareGeminiLive
from .manifest import MANIFEST_PATH, Work, load_manifest


def canned_work(work: Work) -> WorkHandler:
    """The manifest's slow task, the same for both arms whatever was asked."""
    return scripted_work(work.seconds, work.status, work.result)


def copy_for(module: str) -> LiveCopy:
    copy: LiveCopy = importlib.import_module(f"cadence.locales.{module}").COPY
    return copy


def build_arm_app(
    arm: str, copy: LiveCopy, work: Work, model: str = DEFAULT_MODEL
) -> web.Application:
    if arm == "local":  # takes no tool and no Gemini model: ``work`` and ``model`` are unused
        return VoiceAgent.local(copy).app()
    handler = canned_work(work)
    if arm == "on":
        return VoiceAgent(copy, work=handler, model=model).app()
    if arm != "off":
        raise ValueError(f"arm is one of {ARMS}")

    def factory(ws: web.WebSocketResponse) -> BareGeminiLive:
        return BareGeminiLive(
            ws.send_bytes, ws.send_str, model=model, voice=ws.get("voice"), work=handler, copy=copy
        )

    return build_app(factory)


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - runs a server
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    language = load_manifest(MANIFEST_PATH).language(args.lang)
    app = build_arm_app(args.arm, copy_for(language.copy), language.work, args.model)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":  # pragma: no cover
    main()
