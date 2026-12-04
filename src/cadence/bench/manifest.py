"""The versioned scene manifest of ``cadence-bench`` (``scenes_v1.json``).

A scene is one short situation replayed through a live voice session: a noise under the voice,
a sentence with pauses in it, an interruption, a "hı hı", talk meant for someone else, a slow
task. Scenes are fixed per ``bench_version``: changing one means a new manifest and a new
version, so a score is only ever compared with scores of the same scenes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BENCH_VERSION = 1
MANIFEST_PATH = Path(__file__).with_name(f"scenes_v{BENCH_VERSION}.json")

#: What each kind of scene measures (cadence.bench.scenes runs them).
KINDS = ("noise", "midpause", "barge_in", "yield", "side_talk", "work")
EXPECTS = ("speak", "quiet")
COPIES = ("voice_tr", "voice_en")
#: Kinds that first ask a question to get the voice talking, then act on it.
NEEDS_PROMPT = frozenset({"noise", "barge_in", "yield", "work"})
#: Kinds that play one line per repetition (the repetition picks it).
ONE_LINE = frozenset({"midpause", "barge_in", "yield"})


class ManifestError(ValueError):
    """The manifest breaks one of its own rules."""


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    expect: str = "speak"  # "speak": it is for the agent; "quiet": for someone else


@dataclass(frozen=True, slots=True)
class Scene:
    id: str
    kind: str
    language: str
    prompt: str = ""
    lines: tuple[Line, ...] = ()
    noise: str = ""
    pause_ms: int = 0
    quick: bool = False

    def line_for(self, rep: int) -> Line:
        """The line a one-line scene plays on repetition ``rep`` (they take turns)."""
        return self.lines[rep % len(self.lines)]


@dataclass(frozen=True, slots=True)
class Work:
    """The canned slow task both arms get: it runs ``seconds`` and says ``status`` on the way."""

    seconds: float
    status: tuple[str, ...]
    result: str


@dataclass(frozen=True, slots=True)
class Language:
    code: str
    copy: str  # the cadence.locales module whose COPY the Cadence arm speaks with
    say_voice: str  # the macOS voice that plays the user
    work: Work
    scenes: tuple[Scene, ...]


@dataclass(frozen=True, slots=True)
class NoiseClip:
    kind: str
    file: str
    sha256: str


@dataclass(frozen=True, slots=True)
class Manifest:
    version: int
    esc50_commit: str
    esc50_citation: str
    noises: tuple[NoiseClip, ...]
    languages: tuple[Language, ...]

    def language(self, code: str) -> Language:
        for language in self.languages:
            if language.code == code:
                return language
        raise ManifestError(f"no language {code!r} in the manifest")

    def noise_clips(self, kind: str) -> tuple[NoiseClip, ...]:
        return tuple(clip for clip in self.noises if clip.kind == kind)

    def select(
        self,
        *,
        quick: bool = False,
        languages: tuple[str, ...] = (),
        only: tuple[str, ...] = (),
    ) -> list[Scene]:
        """The scenes of a run, in manifest order: ``only`` names scene ids (any language);
        else ``languages`` (all when empty), and with ``quick`` the scenes marked quick."""
        every = [scene for language in self.languages for scene in language.scenes]
        if only:
            known = {scene.id for scene in every}
            missing = [name for name in only if name not in known]
            if missing:
                raise ManifestError(f"unknown scene(s): {', '.join(missing)}")
            return [scene for scene in every if scene.id in only]
        for code in languages:
            self.language(code)  # an unknown language is an error, not an empty run
        return [
            scene
            for scene in every
            if (not languages or scene.language in languages) and (scene.quick or not quick)
        ]


def _need(data: dict[str, Any], key: str, kind: type, where: str) -> Any:
    value = data.get(key)
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise ManifestError(f"{where}: {key!r} must be a {kind.__name__}")
    return value


def _scene(data: dict[str, Any], language: str, noise_kinds: set[str]) -> Scene:
    where = f"scene {data.get('id', '?')!r}"
    scene_id = _need(data, "id", str, where)
    kind = _need(data, "kind", str, where)
    if kind not in KINDS:
        raise ManifestError(f"{where}: unknown kind {kind!r}")
    lines = tuple(
        Line(_need(line, "text", str, where), str(line.get("expect", "speak")))
        for line in data.get("lines", [])
    )
    for line in lines:
        if line.expect not in EXPECTS:
            raise ManifestError(f"{where}: expect must be one of {EXPECTS}")
    scene = Scene(
        id=scene_id,
        kind=kind,
        language=language,
        prompt=str(data.get("prompt", "")),
        lines=lines,
        noise=str(data.get("noise", "")),
        pause_ms=int(data.get("pause_ms", 0)),
        quick=bool(data.get("quick", False)),
    )
    if not scene_id.startswith(f"{language}-"):
        raise ManifestError(f"{where}: an id starts with its language ({language}-)")
    if kind in NEEDS_PROMPT and not scene.prompt:
        raise ManifestError(f"{where}: a {kind} scene needs a prompt")
    if (kind in ONE_LINE or kind == "side_talk") and not lines:
        raise ManifestError(f"{where}: a {kind} scene needs lines")
    if kind == "noise" and scene.noise not in noise_kinds:
        raise ManifestError(f"{where}: no ESC-50 clip of kind {scene.noise!r}")
    if kind == "midpause":
        if scene.pause_ms <= 0:
            raise ManifestError(f"{where}: a midpause scene needs pause_ms > 0")
        if any("{pause}" not in line.text for line in lines):
            raise ManifestError(f"{where}: every midpause line holds {{pause}}")
    return scene


def parse_manifest(data: dict[str, Any]) -> Manifest:
    version = _need(data, "bench_version", int, "manifest")
    if version != BENCH_VERSION:
        raise ManifestError(f"manifest is bench_version {version}, this code runs {BENCH_VERSION}")
    esc50 = _need(data, "esc50", dict, "manifest")
    noises = tuple(
        NoiseClip(
            _need(clip, "kind", str, "esc50 clip"),
            _need(clip, "file", str, "esc50 clip"),
            _need(clip, "sha256", str, "esc50 clip"),
        )
        for clip in esc50.get("clips", [])
    )
    for clip in noises:
        if len(clip.sha256) != 64 or clip.file != Path(clip.file).name:
            raise ManifestError(f"esc50 clip {clip.file!r}: a bare file name and a sha256")
    noise_kinds = {clip.kind for clip in noises}
    languages: list[Language] = []
    seen: set[str] = set()
    for item in _need(data, "languages", list, "manifest"):
        code = _need(item, "code", str, "language")
        copy = _need(item, "copy", str, f"language {code}")
        if copy not in COPIES:
            raise ManifestError(f"language {code}: copy must be one of {COPIES}")
        work_data = _need(item, "work", dict, f"language {code}")
        work = Work(
            float(_need(work_data, "seconds", int, f"language {code} work")),
            tuple(str(s) for s in work_data.get("status", [])),
            _need(work_data, "result", str, f"language {code} work"),
        )
        scenes = tuple(_scene(s, code, noise_kinds) for s in item.get("scenes", []))
        for scene in scenes:
            if scene.id in seen:
                raise ManifestError(f"scene id {scene.id!r} appears twice")
            seen.add(scene.id)
        voice = _need(item, "say_voice", str, f"language {code}")
        languages.append(Language(code, copy, voice, work, scenes))
    return Manifest(
        version=version,
        esc50_commit=_need(esc50, "commit", str, "esc50"),
        esc50_citation=_need(esc50, "citation", str, "esc50"),
        noises=noises,
        languages=tuple(languages),
    )


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(f"cannot read {path}: {error}") from None
    if not isinstance(data, dict):
        raise ManifestError("the manifest is a JSON object")
    return parse_manifest(data)
