"""``cadence-bench``: replay the fixed scenes through a live voice session, arm by arm.

    cadence-bench --quick                  # ~3 minutes: the Turkish quick scenes, once each
    cadence-bench                          # every scene, Turkish and English, 3 repetitions
    cadence-bench --only tr-barge-in --reps 5
    cadence-bench --arms local --quick     # the free on-device engine alone: no key, no network
    cadence-bench --arms off,on,local      # Gemini Live bare, with Cadence, and the local engine
    cadence-bench --prepare                # synthesize the lines, fetch the noises, no session

It starts one local server per arm (``python -m cadence.bench.serve``: Cadence on, the same model
bare, the on-device engine) on ``--port`` and the next ports, plays every scene into them one
session at a time, and writes ``bench/results/<date>-<model>[-quick].json`` and ``.md``;
``<model>`` is the Gemini model, ``local`` for a local-only run, ``<gemini model>+local`` for a
mixed one. ``--on-url`` / ``--off-url`` point it at servers you already run instead. The on and
off arms need ``GEMINI_API_KEY`` (asked for when missing) and a network, and their microphone
audio goes to Google; a run of the local arm alone needs neither. macOS (``say`` speaks the
user). The local engine takes no tool, so the ``work`` scenes are not played to it and its
scorecard says "not measured" on those rows.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..local.gemini_live import DEFAULT_MODEL
from .arms import (
    ARMS,
    START_TIMEOUT_S,
    UNMEASURED,
    measures,
    model_label,
    needs_gemini_key,
    not_measured,
    scenes_for,
)
from .audio import SoundBank
from .manifest import Manifest, Scene, load_manifest
from .scenes import SceneResult, SceneRunner, Timing
from .scoring import score, scorecard_markdown

DEFAULT_PORT = 8790  # 8780 is the everyday voice server's
MAX_LOAD = 8.0  # wait while the 1-minute load average is above this
RETRIES = 1  # a scene run that failed on the network is tried once more


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="cadence-bench", description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="the quick scenes, once each")
    parser.add_argument("--lang", action="append", default=[], help="tr, en (default: all)")
    parser.add_argument("--only", action="append", default=[], help="scene id (repeatable)")
    parser.add_argument("--reps", type=int, default=0, help="repetitions (default 3, quick 1)")
    parser.add_argument(
        "--arms",
        default="off,on",
        help="which arms, in order, of off, on, local (default off,on; local is the free "
        "on-device engine and needs no key)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"first port of the servers the bench starts, one per arm and language "
        f"(default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Gemini Live model id (default {DEFAULT_MODEL})"
    )
    parser.add_argument("--on-url", help="a running Cadence voice server (http://127.0.0.1:PORT)")
    parser.add_argument("--off-url", help="a running baseline server")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("bench/results"),
        help="folder for the JSON report and Markdown scorecard (default bench/results)",
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        default=Path("bench/recordings"),
        help="folder for each scene's stereo WAV and event marks (default bench/recordings)",
    )
    parser.add_argument("--prepare", action="store_true", help="only render and fetch the audio")
    args = parser.parse_args(argv)
    args.arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    if not args.arms or any(arm not in ARMS for arm in args.arms):
        parser.error("--arms takes on, off and/or local")
    if args.reps < 0:
        parser.error("--reps must be positive")
    args.reps = args.reps or (1 if args.quick else 3)
    return args


def machine() -> str:
    """The machine a score was taken on, in one line."""
    parts = [f"{platform.system()} {platform.release()} {platform.machine()}"]
    if sys.platform == "darwin":
        for key, fmt in (("machdep.cpu.brand_string", "{}"), ("hw.memsize", "{} RAM")):
            with contextlib.suppress(Exception):
                value = subprocess.run(
                    ["sysctl", "-n", key], capture_output=True, text=True, check=True
                ).stdout.strip()
                if key == "hw.memsize":
                    value = f"{int(value) // 2**30} GB"
                parts.append(fmt.format(value))
    parts.append(f"load {os.getloadavg()[0]:.1f}")
    return ", ".join(parts)


def build_report(
    results: list[SceneResult],
    *,
    manifest: Manifest,
    scenes: list[Scene],
    model: str,
    quick: bool,
    reps: int,
    date: str,
    machine_line: str,
    arms: list[str],
    selected: list[Scene],
) -> dict[str, Any]:
    rows = [result.as_dict() for result in results]
    usage = {
        arm: {
            "sessions": sum(r.arm == arm for r in results),
            "minutes": round(sum(r.session_s for r in results if r.arm == arm) / 60, 1),
        }
        for arm in sorted({r.arm for r in results})
    }
    return {
        "bench_version": manifest.version,
        "run": {
            "date": date,
            "model": model,
            "machine": machine_line,
            "quick": quick,
            "reps": reps,
            "arms": arms,
            "not_measured": not_measured(arms, selected),
            "scenes": [scene.id for scene in scenes],
            "sessions": len(results),
            "minutes": round(sum(r.session_s for r in results) / 60, 1),
            "usage": usage,
        },
        "noises": {"source": manifest.esc50_citation, "commit": manifest.esc50_commit},
        "scores": score(rows),
        "results": rows,
    }


def write_report(report: dict[str, Any], out: Path) -> tuple[Path, Path]:
    run = report["run"]
    name = f"{run['date']}-{run['model']}{'-quick' if run['quick'] else ''}"
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / f"{name}.json", out / f"{name}.md"
    json_path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(scorecard_markdown(report), encoding="utf-8")
    return json_path, md_path


def prepare(sounds: SoundBank, manifest: Manifest, scenes: list[Scene], reps: int) -> int:
    """Render every line and fetch every noise the run needs; returns how many sounds."""
    total = 0
    for scene in scenes:
        texts = ([scene.prompt] if scene.prompt else []) + [line.text for line in scene.lines]
        for text in texts:
            sounds.line(scene.language, text, scene.pause_ms)
            total += 1
        if scene.kind == "noise":
            for rep in range(min(reps, len(manifest.noise_clips(scene.noise)))):
                sounds.noise(scene.noise, rep)
                total += 1
    return total


def wait_for_quiet_machine(max_load: float = MAX_LOAD, poll_s: float = 15.0) -> None:
    while os.getloadavg()[0] > max_load:
        print(f"load {os.getloadavg()[0]:.1f} > {max_load}: waiting", flush=True)
        time.sleep(poll_s)


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
            return bool(response.status == 200)
    except OSError:
        return False


@contextlib.contextmanager
def arm_server(
    arm: str, language: str, port: int, model: str, log_dir: Path
) -> Iterator[str]:  # pragma: no cover - starts a process that talks to Google
    """Start ``cadence.bench.serve`` for one arm and stop it afterwards."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / f"server-{arm}-{language}.log").open("w")
    command = [sys.executable, "-m", "cadence.bench.serve", "--arm", arm, "--lang", language]
    process = subprocess.Popen(
        [*command, "--port", str(port), "--model", model], stdout=log, stderr=subprocess.STDOUT
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + START_TIMEOUT_S[arm]
        while not healthy(url):
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"the {arm} server did not start; see {log.name}")
            time.sleep(0.5)
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


async def run_scenes(
    runner: SceneRunner,
    urls: dict[str, str],
    scenes: list[Scene],
    reps: int,
    arms: list[str],
    recordings: Path | None,
) -> list[SceneResult]:
    """Every scene, repetition and arm, one session at a time; the arms take turns on each
    repetition so a slow minute on the network hits both. An arm is not played the scenes it
    cannot take (``arms.UNMEASURED``)."""
    results: list[SceneResult] = []
    for scene in scenes:
        for rep in range(reps):
            for arm in arms:
                if not measures(arm, scene.kind):
                    continue
                path = None if recordings is None else recordings / arm / f"{scene.id}-r{rep}.wav"
                result = await runner.run(urls[arm], scene, arm, rep, recording=path)
                for _ in range(RETRIES):
                    if not result.error or result.error == "no_reply":
                        break
                    await asyncio.sleep(2)
                    result = await runner.run(urls[arm], scene, arm, rep, recording=path)
                results.append(result)
                print(f"{arm:3} {scene.id:20} r{rep} {summary_line(result)}", flush=True)
    return results


def summary_line(result: SceneResult) -> str:
    if result.error:
        return f"error {result.error}"
    parts = []
    for key in ("cut_in", "held", "resumed", "tool_called"):
        value = getattr(result, key)
        if value is not None:
            parts.append(f"{key}={value}")
    for key in ("duck_ms", "dead_air_ms"):
        value = getattr(result, key)
        if value is not None:
            parts.append(f"{key}={value:.0f}")
    if result.lines:
        parts.append(
            "lines="
            + ",".join(
                f"{line['expect']}:{'answered' if line['answered'] else 'silent'}"
                for line in result.lines
            )
        )
    replies = [t.reply_ms for t in result.turns if t.reply_ms is not None]
    if replies:
        parts.append("reply_ms=" + ",".join(f"{ms:.0f}" for ms in replies))
    return " ".join(parts) or "no outcome"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest()
    selected = manifest.select(quick=args.quick, languages=tuple(args.lang), only=tuple(args.only))
    if not selected:
        print("no scene selected", file=sys.stderr)
        return 2
    # A scene no chosen arm can take is not run at all (nor its audio prepared).
    scenes = [s for s in selected if any(measures(arm, s.kind) for arm in args.arms)]
    if not scenes:
        print(
            f"no scene left to run: the selected scenes ({', '.join(s.id for s in selected)}) "
            f"are not measured on the {', '.join(args.arms)} arm(s)",
            file=sys.stderr,
        )
        return 2
    for arm, ids in not_measured(args.arms, selected).items():
        why = "; ".join(sorted(set(UNMEASURED[arm].values())))
        print(f"{arm}: not measured on {', '.join(ids)} ({why})", flush=True)
    sounds = SoundBank(manifest)
    print(f"preparing audio for {len(scenes)} scenes...", flush=True)
    count = prepare(sounds, manifest, scenes, args.reps)
    print(f"{count} sounds ready (cache: ~/.cache/cadence/bench)", flush=True)
    if args.prepare:
        return 0
    date = datetime.date.today().isoformat()
    label = model_label(args.arms, args.model)
    stamp = f"{date}-{label}{'-quick' if args.quick else ''}"
    recordings = args.recordings / stamp
    runner = SceneRunner(sounds, timing=Timing())
    results: list[SceneResult] = []
    languages = list(dict.fromkeys(scene.language for scene in scenes))
    given = {arm: url for arm, url in (("on", args.on_url), ("off", args.off_url)) if url}
    if needs_gemini_key(args.arms, given):
        from dotenv import load_dotenv

        from ..local.keys import ensure_gemini_key

        load_dotenv(".env")
        ensure_gemini_key()
    for language in languages:
        wait_for_quiet_machine()
        chosen = [scene for scene in scenes if scene.language == language]
        with contextlib.ExitStack() as stack:  # pragma: no branch
            urls = dict(given)
            for offset, arm in enumerate(args.arms):
                if arm not in urls and scenes_for(arm, chosen):  # pragma: no cover - needs Google
                    urls[arm] = stack.enter_context(
                        arm_server(arm, language, args.port + offset, args.model, recordings)
                    )
            results += asyncio.run(
                run_scenes(runner, urls, chosen, args.reps, args.arms, recordings)
            )
    report = build_report(
        results,
        manifest=manifest,
        scenes=scenes,
        model=label,
        quick=args.quick,
        reps=args.reps,
        date=date,
        machine_line=machine(),
        arms=args.arms,
        selected=selected,
    )
    json_path, md_path = write_report(report, args.out)
    print(scorecard_markdown(report))
    print(f"wrote {json_path} and {md_path}; recordings in {recordings}", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
