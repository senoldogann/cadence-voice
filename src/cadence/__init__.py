"""Cadence: human-like turn-taking for voice agents.

The package is split in two layers:

* the **core** (``events``, ``actions``, ``policy``, ``pace``, ``markers``, ``locales``,
  ``coordinator``) is pure Python. It turns a stream of conversation events into
  conversational actions and never touches audio, the network or the clock;
* the **adapters** (``agent``, ``providers``, ``backchannel_audio``, ``backend``, ``recorder``,
  ``doctor``) connect that core to LiveKit Agents, to speech and language providers and to your
  bot system.

To put a voice on your own project, ``from cadence import VoiceAgent`` (``cadence.voice``,
installed with ``pip install "cadence-voice[voice]"``; docs/INTEGRATION.md).
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Any

try:
    __version__ = version("cadence-voice")
except PackageNotFoundError:  # running from a source checkout that is not installed
    __version__ = "0.0.0+unknown"

__all__ = ["LiveCopy", "VoiceAgent", "__version__"]


def __getattr__(name: str) -> Any:
    # Lazy: the pure core imports without aiohttp or onnxruntime installed.
    if name == "VoiceAgent":
        from .voice import VoiceAgent

        return VoiceAgent
    if name == "LiveCopy":
        from .locales.live import LiveCopy

        return LiveCopy
    raise AttributeError(f"module 'cadence' has no attribute {name!r}")
