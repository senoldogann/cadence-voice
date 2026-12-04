"""Every tunable value in one typed, validated place.

Defaults are conservative starting points taken from the literature and from LiveKit's own
defaults. They are meant to be tuned against recorded conversations (see ``docs/EVALUATION.md``).
Any field can be overridden with an environment variable named ``CADENCE_<FIELD_NAME>``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal, get_type_hints

from .providers.spec import PROFILES, Kind, chain_text, parse_chain

ENV_PREFIX = "CADENCE_"
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True, slots=True)
class Settings:
    # --- language and providers ---------------------------------------------
    language: str = "tr"
    # A profile picks the default provider chains ("cloud": your own keys first, LiveKit
    # Inference behind them; "local": nothing leaves the machine). A chain is "vendor:model,
    # vendor:model": the first entry with credentials is primary, the rest are the failover.
    # Empty means "the profile's chain". See docs/PROVIDERS.md.
    profile: str = "cloud"
    stt: str = ""
    llm: str = ""  # small and fast models do best: time to first token matters most
    tts: str = ""
    tts_voice: str = ""  # a Cartesia voice id; other vendors use their own default voice
    local_stt_url: str = "http://127.0.0.1:8000/v1"  # OpenAI-compatible transcription server
    local_tts_url: str = "http://127.0.0.1:8000/v1"  # OpenAI-compatible speech server (Speaches)
    local_tts_voice: str = (
        ""  # voice name of the local speech server; empty uses the plugin's default
    )
    ollama_url: str = "http://127.0.0.1:11434/v1"
    turn_detector_version: Literal["v1", "v1-mini"] = (
        "v1-mini"  # v1-mini runs locally; v1 is LiveKit's hosted model
    )

    # --- turn detection and interruptions -----------------------------------
    # Silence that ends a speech segment for the voice-activity detector. It is the biggest part
    # of the end-of-turn delay: Silero's own default is 0.55 s and LiveKit's turn detector will
    # not accept less than 0.25 s. The turn detector, not the silence, decides whether a pause
    # ends the turn, so shortening it speeds up replies without cutting people off.
    vad_min_silence_s: float = 0.25
    endpoint_mode: Literal["fixed", "dynamic"] = "dynamic"  # dynamic adapts to the speaker's pauses
    endpoint_min_delay_s: float = 0.3
    endpoint_max_delay_s: float = 2.5
    interrupt_min_duration_s: float = 0.4  # shorter overlapping sounds are not interruptions
    interrupt_min_words: int = 1  # with STT on, LiveKit ignores interruptions shorter than this
    interruption_mode: str = "auto"  # auto | adaptive | vad
    # LiveKit ignores the caller's voice for this long after the agent starts speaking, so that an
    # echo of the agent cannot interrupt it before echo cancellation has settled. Browsers cancel
    # echo from the first second; LiveKit's own default is 3 s, which makes the agent impossible
    # to interrupt early. Raise it for clients without echo cancellation (some phone lines).
    aec_warmup_s: float = 1.0

    # --- backchannels ("mm-hmm") --------------------------------------------
    backchannel_enabled: bool = True
    backchannel_min_speech_s: float = 3.5  # the user must hold the floor this long first
    backchannel_cooldown_s: float = 5.0
    backchannel_max_per_turn: int = 3
    backchannel_min_clause_words: int = 4
    backchannel_volume: float = 0.7

    # --- openers ("hmm", played from memory when the user's turn ends) --------
    opener_enabled: bool = True
    opener_min_user_words: int = 4
    opener_latency_trigger_s: float = 0.6  # only when the answer is expected later than this
    opener_cooldown_turns: int = 1  # turns without an opener in between: 1 = every other turn
    opener_volume: float = 0.9

    # --- fillers ("let me check", spoken, queued before a slow answer) -------
    # A filler is synthesized live and the answer waits behind it, so it only pays off when the
    # answer would otherwise come much later than the filler can: measured first audio of a plain
    # reply is about one second, a filler (about one second long) is worth it above ~1.8 s.
    filler_enabled: bool = True
    filler_min_user_words: int = 4
    filler_latency_trigger_s: float = 1.8  # fill only when recent replies were slower than this
    latency_window: int = 6  # how many recent replies the latency estimate uses
    tool_slow_after_s: float = 0.6  # a bot-system call slower than this earns a filler

    # --- taking the floor and resuming --------------------------------------
    takeover_after_s: float = 30.0
    takeover_after_words: int = 110
    resume_min_chars: int = 25  # shorter interrupted fragments are not worth returning to

    # --- pace mirroring -----------------------------------------------------
    pace_mirroring_enabled: bool = True

    # --- measurement --------------------------------------------------------
    latency_budget_ms: int = 700  # target: user stops speaking -> first agent audio
    metrics_path: str = "metrics/latency.jsonl"
    record_events_path: str = ""  # JSONL of events and actions for replay; empty disables

    def __post_init__(self) -> None:
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(f"invalid setting: {message}")

        require(bool(self.language.strip()), "language must not be empty")
        require(self.profile in PROFILES, f"profile must be one of {sorted(PROFILES)}")
        for kind, explicit in ((Kind.STT, self.stt), (Kind.LLM, self.llm), (Kind.TTS, self.tts)):
            parse_chain(kind, chain_text(kind, explicit, self.profile))  # a typo fails at start-up
        for name in ("local_stt_url", "local_tts_url", "ollama_url"):
            require(
                getattr(self, name).startswith(("http://", "https://")),
                f"{name} must start with http:// or https://",
            )
        require(self.interruption_mode in {"auto", "adaptive", "vad"}, "interruption_mode")
        require(self.turn_detector_version in {"v1", "v1-mini"}, "turn_detector_version")
        require(self.endpoint_mode in {"fixed", "dynamic"}, "endpoint_mode")
        require(0 < self.endpoint_min_delay_s <= self.endpoint_max_delay_s, "endpoint delays")
        require(self.interrupt_min_duration_s >= 0, "interrupt_min_duration_s must be >= 0")
        require(self.aec_warmup_s >= 0, "aec_warmup_s must be >= 0")
        require(0.25 <= self.vad_min_silence_s <= 2.0, "vad_min_silence_s must be in [0.25, 2.0]")
        require(self.interrupt_min_words >= 0, "interrupt_min_words must be >= 0")
        require(self.backchannel_min_speech_s >= 0, "backchannel_min_speech_s must be >= 0")
        require(self.backchannel_cooldown_s >= 0, "backchannel_cooldown_s must be >= 0")
        require(self.backchannel_max_per_turn >= 0, "backchannel_max_per_turn must be >= 0")
        require(self.backchannel_min_clause_words >= 1, "backchannel_min_clause_words must be >= 1")
        require(0 < self.backchannel_volume <= 1, "backchannel_volume must be in (0, 1]")
        require(self.opener_min_user_words >= 1, "opener_min_user_words must be >= 1")
        require(self.opener_latency_trigger_s >= 0, "opener_latency_trigger_s must be >= 0")
        require(self.opener_cooldown_turns >= 0, "opener_cooldown_turns must be >= 0")
        require(0 < self.opener_volume <= 1, "opener_volume must be in (0, 1]")
        require(self.filler_min_user_words >= 1, "filler_min_user_words must be >= 1")
        require(self.filler_latency_trigger_s >= 0, "filler_latency_trigger_s must be >= 0")
        require(self.latency_window >= 1, "latency_window must be >= 1")
        require(self.tool_slow_after_s >= 0, "tool_slow_after_s must be >= 0")
        require(self.takeover_after_s > 0, "takeover_after_s must be > 0")
        require(self.takeover_after_words > 0, "takeover_after_words must be > 0")
        require(self.resume_min_chars >= 1, "resume_min_chars must be >= 1")
        require(self.latency_budget_ms > 0, "latency_budget_ms must be > 0")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``CADENCE_*`` variables. Unknown names are an error (typo guard)."""
        env = os.environ if environ is None else environ
        known = {f.name for f in fields(cls)}
        hints = get_type_hints(cls)
        values: dict[str, Any] = {}
        for key, raw in env.items():
            if not key.startswith(ENV_PREFIX):
                continue
            name = key.removeprefix(ENV_PREFIX).lower()
            if name not in known:
                raise ValueError(f"unknown setting {key!r}; known: {sorted(known)}")
            values[name] = _parse(hints[name], raw, key)
        return cls(**values)

    def chain_for(self, kind: Kind) -> str:
        """The provider chain for ``kind``: the explicit setting, else the profile's default."""
        explicit = {Kind.STT: self.stt, Kind.LLM: self.llm, Kind.TTS: self.tts}[kind]
        return chain_text(kind, explicit, self.profile)

    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a validated copy with some fields replaced."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"unknown settings: {sorted(unknown)}")
        current = {f.name: getattr(self, f.name) for f in fields(self)}
        return Settings(**{**current, **overrides})


def _parse(annotation: Any, raw: str, key: str) -> Any:
    text = raw.strip()
    try:
        if annotation is bool:
            lowered = text.lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
            raise ValueError(f"expected one of {sorted(_TRUE | _FALSE)}")
        if annotation is int:
            return int(text)
        if annotation is float:
            return float(text)
        return text
    except ValueError as exc:
        raise ValueError(f"cannot read {key}={raw!r}: {exc}") from exc
