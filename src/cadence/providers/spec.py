"""Which speech and language providers a call may use, as plain data.

A *chain* is an ordered list of providers for one job (speech-to-text, language model or
text-to-speech), written ``vendor:model`` and separated by commas::

    CADENCE_STT="deepgram:nova-3, inference:deepgram/nova-3"

The first usable entry is the primary; the rest are the failover. An entry is *usable* when the
credentials it needs are present, so a chain can list every provider you might ever want and still
work with a single key: entries without credentials are skipped, and each key you add later
becomes redundancy instead of a requirement.

This module is pure (no LiveKit, no environment, no sockets). The environment is passed in by
the caller; ``cadence.providers.build`` turns a resolved chain into live LiveKit objects.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlparse


class Kind(StrEnum):
    """The three jobs a provider can do in a call."""

    STT = "stt"
    LLM = "llm"
    TTS = "tts"


#: Environment variables a vendor needs before an entry for it is usable. A vendor that needs
#: none runs on the user's own machine (its reachability is checked by ``cadence doctor``).
CREDENTIALS: Mapping[str, tuple[str, ...]] = {
    # LiveKit Inference: one key, many models. The key of the LiveKit Cloud project that carries
    # the call also works (``missing_inference_credentials``); a self-hosted LiveKit server has
    # no inference service, so there the explicit pair is needed.
    "inference": ("LIVEKIT_INFERENCE_API_KEY", "LIVEKIT_INFERENCE_API_SECRET"),
    "deepgram": ("DEEPGRAM_API_KEY",),
    "cartesia": ("CARTESIA_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "ollama": (),
    "local": (),  # any OpenAI-compatible server on your own machine or network
}

_CLOUD_HOST_SUFFIX = ".livekit.cloud"


def missing_inference_credentials(env: Mapping[str, str]) -> tuple[str, ...]:
    """LiveKit Inference accepts ``LIVEKIT_INFERENCE_API_KEY`` and ``..._SECRET``, or, when the
    call itself runs on LiveKit Cloud, the project's ``LIVEKIT_API_KEY`` and ``..._SECRET``.
    Against a self-hosted server the project key would be rejected (401), so it does not count."""

    def present(*names: str) -> bool:
        return all(env.get(name, "").strip() for name in names)

    if present("LIVEKIT_INFERENCE_API_KEY", "LIVEKIT_INFERENCE_API_SECRET"):
        return ()
    host = urlparse(env.get("LIVEKIT_URL", "")).hostname or ""
    if host.endswith(_CLOUD_HOST_SUFFIX) and present("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        return ()
    return CREDENTIALS["inference"]


VENDORS: Mapping[Kind, frozenset[str]] = {
    Kind.STT: frozenset({"inference", "deepgram", "openai", "local"}),
    Kind.LLM: frozenset({"inference", "openai", "anthropic", "ollama"}),
    Kind.TTS: frozenset({"inference", "cartesia", "openai", "local"}),
}

#: Chains used when the user names none. For speech, direct providers come first because they bill
#: the user's own credit and LiveKit Inference is the zero-setup safety net behind them. For the
#: language model the order follows measured time to first token (``tools/measure_llm_ttft.py``,
#: see docs/PROVIDERS.md): first-audio latency is mostly that number.
PROFILES: Mapping[str, Mapping[Kind, str]] = {
    "cloud": {
        Kind.STT: "deepgram:nova-3, inference:deepgram/nova-3",
        Kind.LLM: "inference:openai/gpt-4.1-mini, anthropic:claude-haiku-5-5, openai:gpt-4.1-mini",
        Kind.TTS: "cartesia:sonic-3, inference:cartesia/sonic-3",
    },
    # Nothing leaves the machine: a Speaches server (STT and TTS) and Ollama, see docs/PROVIDERS.md.
    # Whisper small runs on any CPU; use large-v3-turbo with a GPU (12.9% vs 21.7% word error rate
    # on Turkish). The Turkish TTS voice is Piper's only one with a published licence, and it is
    # non-commercial.
    "local": {
        Kind.STT: "local:Systran/faster-whisper-small",
        Kind.LLM: "ollama:gemma3:4b",
        Kind.TTS: "local:speaches-ai/piper-tr_TR-dfki-medium",
    },
}


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    kind: Kind
    vendor: str
    model: str

    def __str__(self) -> str:
        return f"{self.vendor}:{self.model}"

    def missing_credentials(self, env: Mapping[str, str]) -> tuple[str, ...]:
        """Names of the required variables that are absent or blank in ``env``."""
        if self.vendor == "inference":
            return missing_inference_credentials(env)
        return tuple(name for name in CREDENTIALS[self.vendor] if not env.get(name, "").strip())


@dataclass(frozen=True, slots=True)
class Skipped:
    """A chain entry that cannot run, and why."""

    spec: ProviderSpec
    missing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Resolution:
    """A chain after credentials were checked against an environment."""

    kind: Kind
    usable: tuple[ProviderSpec, ...]
    skipped: tuple[Skipped, ...]

    @property
    def primary(self) -> ProviderSpec | None:
        return self.usable[0] if self.usable else None

    @property
    def has_failover(self) -> bool:
        return len(self.usable) > 1

    def describe_shortfall(self) -> str:
        """Human-readable reason nothing is usable, naming the variables that would fix it."""
        needed = sorted({name for item in self.skipped for name in item.missing})
        return (
            f"no usable {self.kind.value} provider; set one of: {', '.join(needed)}"
            if needed
            else f"no {self.kind.value} provider configured"
        )


def parse_spec(kind: Kind, text: str) -> ProviderSpec:
    """Read one ``vendor:model`` entry. Only the first colon separates the vendor, so models
    that contain colons (``ollama:qwen3:8b``) and slashes (``inference:deepgram/nova-3``) work."""
    vendor, separator, model = text.strip().partition(":")
    vendor, model = vendor.strip().lower(), model.strip()
    if not separator or not vendor or not model:
        raise ValueError(f"{kind.value} provider {text!r} must look like 'vendor:model'")
    if vendor not in VENDORS[kind]:
        raise ValueError(
            f"unknown {kind.value} vendor {vendor!r}; choose one of {sorted(VENDORS[kind])}"
        )
    return ProviderSpec(kind=kind, vendor=vendor, model=model)


def parse_chain(kind: Kind, text: str) -> tuple[ProviderSpec, ...]:
    """Read a comma-separated chain. Empty entries are ignored; duplicates and empty chains are
    errors because they are always a typo."""
    specs = tuple(parse_spec(kind, part) for part in text.split(",") if part.strip())
    if not specs:
        raise ValueError(f"the {kind.value} chain is empty")
    if len(set(specs)) != len(specs):
        raise ValueError(f"the {kind.value} chain lists the same provider twice: {text!r}")
    return specs


def chain_text(kind: Kind, explicit: str, profile: str) -> str:
    """The chain to use: the explicit one, else the profile's default."""
    return explicit.strip() or PROFILES[profile][kind]


def resolve(kind: Kind, text: str, env: Mapping[str, str]) -> Resolution:
    """Split a chain into the entries that can run with ``env`` and the ones that cannot."""
    usable: list[ProviderSpec] = []
    skipped: list[Skipped] = []
    for spec in parse_chain(kind, text):
        missing = spec.missing_credentials(env)
        if missing:
            skipped.append(Skipped(spec, missing))
        else:
            usable.append(spec)
    return Resolution(kind=kind, usable=tuple(usable), skipped=tuple(skipped))
