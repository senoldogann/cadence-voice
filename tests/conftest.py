"""Shared fixtures.

Importing ``cadence.agent`` loads the developer's ``.env`` into the process, so without this
fixture a test would pass or fail depending on which keys happen to be on the machine.
"""

import os

import pytest
from livekit.agents import llm, stt, tts

#: Variables that decide which providers exist; every test starts without them.
_PROVIDER_VARIABLES = (
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "LIVEKIT_INFERENCE_API_KEY",
    "LIVEKIT_INFERENCE_API_SECRET",
    "LIVEKIT_INFERENCE_URL",
    "DEEPGRAM_API_KEY",
    "CARTESIA_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "BOT_API_URL",
    "BOT_API_TOKEN",
)


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROVIDER_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name in [n for n in os.environ if n.startswith("CADENCE_")]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_provider_prewarm(monkeypatch: pytest.MonkeyPatch) -> None:
    """``AgentSession`` warms its providers up on start; some plugins then call their vendor's
    API (Anthropic lists its models). A dummy key must never cause a real request."""
    for base in (llm.LLM, stt.STT, tts.TTS):
        monkeypatch.setattr(base, "prewarm", lambda self, **_: None)
