"""``VoiceAgent.local``: what it refuses and what one connection is made of (no model, no GPU)."""

import dataclasses
from collections.abc import AsyncIterator
from typing import cast

import pytest

from cadence.local.agent import LocalVoiceAgent
from cadence.local.apple import AppleSpeechToText
from cadence.local.mlx_brain import MlxBrain, MlxEngine, MlxRuntime
from cadence.locales import voice_en, voice_tr
from cadence.locales.live import LiveCopy
from cadence.markers import MarkerFunction
from cadence.voice import VoiceAgent


async def drop_bytes(data: bytes) -> None:
    pass


async def drop_text(text: str) -> None:
    pass


class SilentVoice:
    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        yield b""


def loaded(agent: LocalVoiceAgent) -> LocalVoiceAgent:
    """Stand in for ``load()``: a voice and a runtime that never touch torch or the GPU."""
    local = agent.copy.local
    assert local is not None
    agent._tts = SilentVoice()
    agent._runtime = MlxRuntime(cast(MlxEngine, object()), local)
    return agent


def test_a_copy_without_a_local_persona_is_refused() -> None:
    with pytest.raises(ValueError, match="no local persona"):
        VoiceAgent.local(dataclasses.replace(voice_en.COPY, local=None))


def test_a_language_the_local_engine_does_not_speak_is_refused() -> None:
    with pytest.raises(ValueError, match="'de-DE'"):
        VoiceAgent.local(dataclasses.replace(voice_en.COPY, language_code="de-DE"))


def test_a_conversation_needs_the_agent_loaded() -> None:
    agent = VoiceAgent.local(voice_en.COPY)
    with pytest.raises(RuntimeError, match="load"):
        agent.conversation(drop_bytes, drop_text)


@pytest.mark.parametrize(
    ("copy", "dictation", "opener"),
    [(voice_en.COPY, "en-US", "well"), (voice_tr.COPY, "tr-TR", "şey")],
)
def test_one_connection_hears_thinks_and_reacts_in_the_copys_language(
    copy: LiveCopy, dictation: str, opener: str
) -> None:
    agent = loaded(VoiceAgent.local(copy))
    conversation = agent.conversation(drop_bytes, drop_text)

    stt = conversation._stt
    assert isinstance(stt, AppleSpeechToText)
    assert stt._locale == dictation
    brain = conversation._brain
    assert isinstance(brain, MlxBrain)
    assert brain._copy is copy.local
    assert conversation._listening is copy.listening
    assert opener in conversation._locale.markers[MarkerFunction.OPENER]
