"""``cadence doctor``: find out before a call does which providers will run and whether they work.

Without flags it reads the configuration only: which provider of each kind is primary, which is
the failover, which keys are missing, and whether the local servers you configured answer.

With ``--live`` it also makes one small real request to every usable provider: the language model
answers the locale's greeting prompt, the text-to-speech voices the locale's probe phrase, and
every speech-to-text provider transcribes that audio again. The loopback proves the credentials,
the network path and the language setting in a few seconds, and prints the latency of each.
Clean synthetic speech says nothing about accuracy on a noisy microphone; use recorded calls
(``docs/EVALUATION.md``) for that.

The exit code is 1 when a kind has no usable provider or a live probe of a primary fails.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import aiohttp
from dotenv import load_dotenv

from .backend import EchoBackend, backend_from_env
from .locales import Locale, get_locale
from .providers.spec import Kind, ProviderSpec, Resolution, resolve
from .settings import Settings

#: Probes run side by side, so this is also the longest a whole ``--live`` run can take per stage.
_DEFAULT_PROBE_TIMEOUT_S = 10.0
#: LiveKit's ``FallbackAdapter`` drops a language model that has not answered after 5 s, so a slower
#: answer is a failure in a call even though it would arrive.
_LLM_FAILOVER_MS = 5000.0
_ENDPOINT_TIMEOUT_S = 2.0
#: Share of the probe phrase's words that must come back for a loopback to count as understood.
_UNDERSTOOD_RATIO = 0.6
_LIVEKIT_VARIABLES = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")


class Level(StrEnum):
    OK = "ok"
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"


_MARK = {Level.OK: "✓", Level.INFO: "·", Level.WARN: "!", Level.FAIL: "✗"}


@dataclass(frozen=True, slots=True)
class Line:
    level: Level
    text: str

    def __str__(self) -> str:
        return f"  {_MARK[self.level]} {self.text}"


# --- static checks -------------------------------------------------------------------------


def check_plan(cfg: Settings, env: Mapping[str, str]) -> tuple[dict[Kind, Resolution], list[Line]]:
    """What the configuration would run, judged against ``env``. Reads nothing else."""
    lines = [Line(Level.INFO, f"profile {cfg.profile}, language {cfg.language}")]
    missing = [name for name in _LIVEKIT_VARIABLES if not env.get(name, "").strip()]
    if missing:
        lines.append(Line(Level.FAIL, f"the worker cannot connect: set {', '.join(missing)}"))
    else:
        lines.append(Line(Level.OK, "LiveKit connection variables are set"))

    resolutions: dict[Kind, Resolution] = {}
    for kind in (Kind.STT, Kind.LLM, Kind.TTS):
        resolution = resolve(kind, cfg.chain_for(kind), env)
        resolutions[kind] = resolution
        label = kind.value.upper()
        if not resolution.usable:
            lines.append(Line(Level.FAIL, f"{label}: {resolution.describe_shortfall()}"))
        for index, spec in enumerate(resolution.usable):
            role = "primary" if index == 0 else "failover"
            lines.append(Line(Level.OK, f"{label} {role}: {spec}"))
        for item in resolution.skipped:
            lines.append(
                Line(Level.INFO, f"{label} skipped: {item.spec} (set {', '.join(item.missing)})")
            )
        if resolution.usable and not resolution.has_failover:
            lines.append(
                Line(
                    Level.WARN,
                    f"{label} has no failover: one provider outage ends the call. "
                    "Add credentials for a second provider or point the chain at a local server.",
                )
            )

    backend = backend_from_env(env)
    if isinstance(backend, EchoBackend):
        lines.append(Line(Level.INFO, "bot backend: echo (BOT_API_URL is not set)"))
    else:
        lines.append(Line(Level.OK, "bot backend: BOT_API_URL is set"))
    return resolutions, lines


@dataclass(frozen=True, slots=True)
class LocalEndpoint:
    name: str
    url: str
    primary: bool  # a primary that is down fails the check; a down failover only warns


def local_endpoints(
    cfg: Settings, resolutions: Mapping[Kind, Resolution]
) -> dict[str, LocalEndpoint]:
    """The servers on your own machine or network that the usable chains depend on."""
    endpoints: dict[str, LocalEndpoint] = {}
    for kind, resolution in resolutions.items():
        for index, spec in enumerate(resolution.usable):
            if spec.vendor == "local" and kind is Kind.STT:
                name, url = "local STT server", cfg.local_stt_url
            elif spec.vendor == "local" and kind is Kind.TTS:
                name, url = "local TTS server", cfg.local_tts_url
            elif spec.vendor == "ollama":
                name, url = "Ollama", cfg.ollama_url
            else:
                continue
            known = endpoints.get(name)
            endpoints[name] = LocalEndpoint(
                name, url, primary=index == 0 or bool(known and known.primary)
            )
    return endpoints


async def check_endpoint(endpoint: LocalEndpoint) -> Line:
    """An OpenAI-compatible server answers ``GET <base>/models``; any HTTP answer (even 401 or
    404) proves something is listening, a refused connection or a timeout does not."""
    timeout = aiohttp.ClientTimeout(total=_ENDPOINT_TIMEOUT_S)
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(f"{endpoint.url.rstrip('/')}/models") as response,
        ):
            return Line(
                Level.OK, f"{endpoint.name} answers at {endpoint.url} (HTTP {response.status})"
            )
    except (aiohttp.ClientError, TimeoutError) as exc:
        return Line(
            Level.FAIL if endpoint.primary else Level.WARN,
            f"{endpoint.name} does not answer at {endpoint.url}: {type(exc).__name__}"
            + ("" if endpoint.primary else " (it is only a failover)"),
        )


# --- live probes ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Probe:
    spec: ProviderSpec
    ok: bool
    first_ms: float | None
    detail: str

    def line(self) -> Line:
        timing = "" if self.first_ms is None else f"first output {self.first_ms:.0f} ms, "
        return Line(
            Level.OK if self.ok else Level.FAIL,
            f"{self.spec.kind.value.upper()} {self.spec}: {timing}{self.detail}",
        )


def failed_probe(spec: ProviderSpec, exc: BaseException) -> Probe:
    reason = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return Probe(spec, False, None, f"{type(exc).__name__}: {reason}"[:200])


def understood_ratio(locale: Locale, expected: str, heard: str) -> float:
    """Share of the expected words that were heard (a loopback check, not a word error rate)."""
    wanted = locale.tokens(expected)
    got = set(locale.tokens(heard))
    return sum(word in got for word in wanted) / len(wanted) if wanted else 0.0


async def probe_llm(spec: ProviderSpec, instance: Any, prompt: str) -> Probe:
    from livekit.agents import llm

    context = llm.ChatContext()
    context.add_message(role="user", content=prompt)
    started = time.perf_counter()
    first_ms: float | None = None
    words = 0
    async with instance.chat(chat_ctx=context) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                if first_ms is None:
                    first_ms = (time.perf_counter() - started) * 1000
                words += len(chunk.delta.content.split())
    total_ms = (time.perf_counter() - started) * 1000
    detail = f"answered in {total_ms:.0f} ms"
    if first_ms is not None and first_ms > _LLM_FAILOVER_MS:
        return Probe(spec, False, first_ms, f"{detail}; a call gives up on a model after 5 s")
    return Probe(spec, first_ms is not None, first_ms, detail)


async def probe_tts(spec: ProviderSpec, instance: Any, phrase: str) -> tuple[Probe, list[Any]]:
    started = time.perf_counter()
    first_ms: float | None = None
    frames: list[Any] = []
    async with instance.synthesize(phrase) as stream:
        async for event in stream:
            if first_ms is None:
                first_ms = (time.perf_counter() - started) * 1000
            frames.append(event.frame)
    seconds = sum(frame.duration for frame in frames)
    return Probe(spec, bool(frames), first_ms, f"{seconds:.1f} s of audio"), frames


async def probe_stt(spec: ProviderSpec, instance: Any, frames: list[Any], locale: Locale) -> Probe:
    from livekit import rtc
    from livekit.agents import stt

    started = time.perf_counter()
    heard = ""
    if instance.capabilities.streaming:
        stream = instance.stream(language=locale.code)
        try:
            for frame in frames:
                stream.push_frame(frame)
            stream.end_input()
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                    heard = f"{heard} {event.alternatives[0].text}".strip()
        finally:
            await stream.aclose()
    else:
        event = await instance.recognize(
            buffer=rtc.combine_audio_frames(frames), language=locale.code
        )
        heard = event.alternatives[0].text if event.alternatives else ""
    elapsed_ms = (time.perf_counter() - started) * 1000
    ratio = understood_ratio(locale, locale.probe_phrase, heard)
    return Probe(
        spec,
        ratio >= _UNDERSTOOD_RATIO,
        None,
        f"understood {ratio:.0%} of the words of the TTS loopback in {elapsed_ms:.0f} ms",
    )


async def _guarded(spec: ProviderSpec, work: Awaitable[Probe], timeout_s: float) -> Probe:
    """Run one probe with a deadline; any failure becomes a failed ``Probe``."""
    try:
        return await asyncio.wait_for(work, timeout_s)
    except Exception as exc:  # a probe reports every failure; it must never raise
        return failed_probe(spec, exc)


async def run_live_probes(
    cfg: Settings,
    locale: Locale,
    resolutions: Mapping[Kind, Resolution],
    timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
) -> list[Probe]:
    """One request to every usable provider, side by side. Speech-to-text is fed with the first
    voice that worked, so a broken TTS is reported once and the STT results say what they could
    not test. The result is ordered LLM, TTS, STT, each in chain order."""
    from .providers.build import REGISTRY

    def create(spec: ProviderSpec) -> Any:
        return REGISTRY[(spec.kind, spec.vendor)](spec, cfg, locale)

    async def llm_probe(spec: ProviderSpec) -> Probe:
        try:
            instance = create(spec)
        except Exception as exc:
            return failed_probe(spec, exc)
        work = probe_llm(spec, instance, locale.greeting_instruction)
        return await _guarded(spec, work, timeout_s)

    async def tts_probe(spec: ProviderSpec) -> tuple[Probe, list[Any]]:
        try:
            instance = create(spec)
            return await asyncio.wait_for(probe_tts(spec, instance, locale.probe_phrase), timeout_s)
        except Exception as exc:
            return failed_probe(spec, exc), []

    async def stt_probe(spec: ProviderSpec, frames: list[Any]) -> Probe:
        if not frames:
            return Probe(spec, False, None, "not tested: no text-to-speech audio to feed it")
        try:
            instance = create(spec)
        except Exception as exc:
            return failed_probe(spec, exc)
        return await _guarded(spec, probe_stt(spec, instance, frames, locale), timeout_s)

    llm_probes, tts_results = await asyncio.gather(
        asyncio.gather(*(llm_probe(spec) for spec in resolutions[Kind.LLM].usable)),
        asyncio.gather(*(tts_probe(spec) for spec in resolutions[Kind.TTS].usable)),
    )
    frames: list[Any] = next((audio for probe, audio in tts_results if probe.ok), [])
    stt_probes = await asyncio.gather(
        *(stt_probe(spec, frames) for spec in resolutions[Kind.STT].usable)
    )
    return [*llm_probes, *(probe for probe, _ in tts_results), *stt_probes]


def primary_failed(probes: Sequence[Probe], resolutions: Mapping[Kind, Resolution]) -> bool:
    primaries = {resolution.primary for resolution in resolutions.values()}
    return any(not probe.ok and probe.spec in primaries for probe in probes)


# --- command line --------------------------------------------------------------------------


async def run(
    cfg: Settings,
    env: Mapping[str, str],
    *,
    live: bool,
    timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,
) -> int:
    from livekit.agents.utils import http_context

    locale = get_locale(cfg.language)
    resolutions, lines = check_plan(cfg, env)
    for endpoint in local_endpoints(cfg, resolutions).values():
        lines.append(await check_endpoint(endpoint))
    print("Configuration")
    for line in lines:
        print(line)
    failed = any(line.level is Level.FAIL for line in lines)

    if live:
        print("\nLive probes (one small request per provider)")
        async with http_context.open():
            probes = await run_live_probes(cfg, locale, resolutions, timeout_s)
        for probe in probes:
            print(probe.line())
        failed = failed or primary_failed(probes, resolutions)

    print("\nResult:", "NOT ready" if failed else "ready")
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cadence doctor",
        description="Check which speech and language providers a call would use.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="also send one small real request to every usable provider (uses a little credit)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=_DEFAULT_PROBE_TIMEOUT_S,
        help="seconds each live probe may take (raise it for local models on a slow machine)",
    )
    args = parser.parse_args(argv)
    load_dotenv(".env")
    return asyncio.run(
        run(Settings.from_env(), dict(os.environ), live=args.live, timeout_s=args.timeout)
    )
