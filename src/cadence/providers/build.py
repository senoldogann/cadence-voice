"""Turn resolved provider chains into LiveKit speech objects.

This is the only module that knows how each vendor is constructed. Adding a vendor means adding
one factory function and one line in the registry below, plus its credentials in
``cadence.providers.spec``. Plugins are imported when their factory runs, so a vendor whose
package is not installed only fails if you actually use it.

A chain with one usable entry yields that provider unchanged; a chain with several yields
LiveKit's ``FallbackAdapter``, which moves to the next entry when the current one fails and
returns to the primary once it recovers.
"""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from livekit.agents import llm, stt, tts

from ..locales import Locale
from ..settings import Settings
from .spec import Kind, ProviderSpec, Resolution, resolve

log = logging.getLogger("cadence.providers")

Factory = Callable[[ProviderSpec, Settings, Locale], Any]

#: The OpenAI SDK refuses to start without a key; servers on your own machine ignore it.
_LOCAL_API_KEY = "not-needed"

#: Languages for which Cartesia ``sonic`` models return word timestamps.
_CARTESIA_ALIGNED_LANGUAGES = frozenset({"en", "de", "es", "fr"})


#: The package that implements each vendor. ``inference`` ships with ``livekit-agents`` itself.
_PLUGIN_MODULES: Mapping[str, str] = {
    "deepgram": "livekit.plugins.deepgram",
    "cartesia": "livekit.plugins.cartesia",
    "openai": "livekit.plugins.openai",
    "anthropic": "livekit.plugins.anthropic",
    "ollama": "livekit.plugins.openai",  # Ollama speaks the OpenAI protocol
    "local": "livekit.plugins.openai",
}


class ProviderError(RuntimeError):
    """No provider of one kind could be created."""


def preload_plugins(cfg: Settings, env: Mapping[str, str] | None = None) -> list[str]:
    """Import the plugins the usable chains need, once per worker process and before any call.

    Importing a plugin is slow (the Anthropic SDK alone holds the event loop for several seconds),
    and done during the first call it delays the greeting and every audio frame behind it.
    A plugin that cannot be imported is logged and left for ``build_pipeline`` to skip.
    """
    environment = os.environ if env is None else env
    wanted: dict[str, None] = {}
    for kind in (Kind.STT, Kind.LLM, Kind.TTS):
        for spec in resolve(kind, cfg.chain_for(kind), environment).usable:
            if spec.vendor in _PLUGIN_MODULES:
                wanted[_PLUGIN_MODULES[spec.vendor]] = None
    loaded: list[str] = []
    for module in wanted:
        try:
            importlib.import_module(module)
            loaded.append(module)
        except ImportError:
            log.warning(
                "plugin %s is not installed; chain entries that need it will be skipped", module
            )
    return loaded


# --- speech to text ------------------------------------------------------------------------


def _stt_inference(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.agents import inference

    return inference.STT(model=spec.model, language=locale.code)


def _stt_deepgram(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import deepgram

    return deepgram.STT(model=spec.model, language=locale.code)


def _stt_openai(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    return openai.STT(model=spec.model, language=locale.code)


def _stt_local(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    return openai.STT(
        model=spec.model,
        language=locale.code,
        base_url=cfg.local_stt_url,
        api_key=_LOCAL_API_KEY,
    )


# --- language models -----------------------------------------------------------------------


def _llm_inference(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.agents import inference

    return inference.LLM(model=spec.model)


def _llm_openai(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    return openai.LLM(model=spec.model)


def _llm_anthropic(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import anthropic

    return anthropic.LLM(model=spec.model)


def _llm_ollama(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    return openai.LLM.with_ollama(model=spec.model, base_url=cfg.ollama_url)


# --- text to speech ------------------------------------------------------------------------


def _has_word_timestamps(model: str, language: str) -> bool:
    """Without word timestamps LiveKit estimates what was spoken before an interruption from the
    speaking rate; with them it knows."""
    return "preview" in model or language in _CARTESIA_ALIGNED_LANGUAGES


def _tts_cartesia(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import cartesia

    options: dict[str, Any] = {
        "model": spec.model,
        "language": locale.code,
        "word_timestamps": _has_word_timestamps(spec.model, locale.code),
    }
    if cfg.tts_voice:
        options["voice"] = cfg.tts_voice
    return cartesia.TTS(**options)


def _tts_inference(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.agents import inference

    options: dict[str, Any] = {"model": spec.model, "language": locale.code}
    if spec.model.startswith("cartesia"):
        if cfg.tts_voice:
            options["voice"] = cfg.tts_voice
        if _has_word_timestamps(spec.model, locale.code):
            options["extra_kwargs"] = {"add_timestamps": True}
    return inference.TTS(**options)


def _tts_openai(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    return openai.TTS(model=spec.model)


def _tts_local(spec: ProviderSpec, cfg: Settings, locale: Locale) -> Any:
    from livekit.plugins import openai

    options: dict[str, Any] = {
        "model": spec.model,
        "base_url": cfg.local_tts_url,
        "api_key": _LOCAL_API_KEY,
    }
    if cfg.local_tts_voice:
        options["voice"] = cfg.local_tts_voice
    return openai.TTS(**options)


REGISTRY: Mapping[tuple[Kind, str], Factory] = {
    (Kind.STT, "inference"): _stt_inference,
    (Kind.STT, "deepgram"): _stt_deepgram,
    (Kind.STT, "openai"): _stt_openai,
    (Kind.STT, "local"): _stt_local,
    (Kind.LLM, "inference"): _llm_inference,
    (Kind.LLM, "openai"): _llm_openai,
    (Kind.LLM, "anthropic"): _llm_anthropic,
    (Kind.LLM, "ollama"): _llm_ollama,
    (Kind.TTS, "inference"): _tts_inference,
    (Kind.TTS, "cartesia"): _tts_cartesia,
    (Kind.TTS, "openai"): _tts_openai,
    (Kind.TTS, "local"): _tts_local,
}


# --- composing a chain ---------------------------------------------------------------------


def _create_all(
    resolution: Resolution, cfg: Settings, locale: Locale
) -> tuple[list[ProviderSpec], list[Any]]:
    """Create every usable entry; one that cannot be created is logged and left out, so a missing
    plugin or a bad option costs that provider and not the call."""
    created_specs: list[ProviderSpec] = []
    instances: list[Any] = []
    failures: list[str] = []
    for spec in resolution.usable:
        try:
            instances.append(REGISTRY[(resolution.kind, spec.vendor)](spec, cfg, locale))
            created_specs.append(spec)
        except Exception as exc:  # a plugin may raise anything while it validates its options
            failures.append(f"{spec}: {type(exc).__name__}: {exc}")
            log.warning("%s provider %s could not be created: %s", resolution.kind, spec, exc)
    if not instances:
        detail = "; ".join(failures) or resolution.describe_shortfall()
        raise ProviderError(f"cannot build the {resolution.kind.value} provider: {detail}")
    return created_specs, instances


def _announce_availability(adapter: Any, event: str, attribute: str, kind: Kind) -> None:
    """Log when the adapter gives up on a provider or gets it back (never any user content)."""

    def on_change(ev: Any) -> None:
        provider = getattr(ev, attribute, None)
        label = f"{getattr(provider, 'provider', '?')}/{getattr(provider, 'model', '?')}"
        log.warning(
            "%s provider %s is %s",
            kind.value,
            label,
            "available again" if ev.available else "unavailable; using the next one",
        )

    adapter.on(event, on_change)


@dataclass(frozen=True, slots=True)
class Pipeline:
    """The three speech providers of one call and the chains that are really running."""

    stt: stt.STT[Any]
    llm: llm.LLM[Any]
    tts: tts.TTS[Any]
    chains: Mapping[Kind, tuple[ProviderSpec, ...]]

    def summary(self) -> str:
        """One line for the log, e.g. ``stt=deepgram:nova-3 > inference:deepgram/nova-3 | ...``."""
        return " | ".join(
            f"{kind.value}={' > '.join(str(spec) for spec in chain)}"
            for kind, chain in self.chains.items()
        )

    def voice_key(self, voice: str, language: str) -> str:
        """Identifies the voice that renders backchannel clips, for the clip cache."""
        return f"{'>'.join(str(spec) for spec in self.chains[Kind.TTS])}|{voice}|{language}"


def build_pipeline(
    cfg: Settings, locale: Locale, vad: Any, env: Mapping[str, str] | None = None
) -> Pipeline:
    """Resolve the three chains against ``env`` (default: the process environment) and create
    the providers. Raises ``ProviderError`` naming the variables to set when a kind has none."""
    environment = os.environ if env is None else env
    resolutions = {
        kind: resolve(kind, cfg.chain_for(kind), environment)
        for kind in (Kind.STT, Kind.LLM, Kind.TTS)
    }

    stt_specs, stt_instances = _create_all(resolutions[Kind.STT], cfg, locale)
    llm_specs, llm_instances = _create_all(resolutions[Kind.LLM], cfg, locale)
    tts_specs, tts_instances = _create_all(resolutions[Kind.TTS], cfg, locale)

    speech_to_text: Any = stt_instances[0]
    if len(stt_instances) > 1:
        speech_to_text = stt.FallbackAdapter(stt_instances, vad=vad)
        _announce_availability(speech_to_text, "stt_availability_changed", "stt", Kind.STT)
    language_model: Any = llm_instances[0]
    if len(llm_instances) > 1:
        language_model = llm.FallbackAdapter(llm_instances)
        _announce_availability(language_model, "llm_availability_changed", "llm", Kind.LLM)
    text_to_speech: Any = tts_instances[0]
    if len(tts_instances) > 1:
        text_to_speech = tts.FallbackAdapter(tts_instances)
        _announce_availability(text_to_speech, "tts_availability_changed", "tts", Kind.TTS)

    pipeline = Pipeline(
        stt=speech_to_text,
        llm=language_model,
        tts=text_to_speech,
        chains={
            Kind.STT: tuple(stt_specs),
            Kind.LLM: tuple(llm_specs),
            Kind.TTS: tuple(tts_specs),
        },
    )
    log.info("providers: %s", pipeline.summary())
    return pipeline
