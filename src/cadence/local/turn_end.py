"""When the user's turn is over: Smart Turn v3 listens to how the speech ends, not to the silence.

Google's own end-of-turn detection waits for a fixed silence (300 ms here) and then answers, so a
person who stops to think ("yani... nasıl desem...") is answered half-way through, and one who
has clearly finished still waits for the full silence plus Google's margin. Smart Turn
(pipecat-ai/smart-turn-v3, BSD-2-Clause, 8 MB int8 ONNX, Whisper-tiny encoder; 96.8 % accuracy on
its Turkish test set, benchmarks/smart-turn-v3.2-cpu.md) hears the intonation and the last words
and says whether the speaker is done. The bridge then ends the turn itself (Gemini Live with
``automaticActivityDetection.disabled`` and ``activityStart`` / ``activityEnd``):

- the last 8 s of the turn are judged (about 45 ms on this Mac) just before the quiet reaches
  ``EARLY_CHECK_MS`` (200 ms), and again just before ``CHECK_MS`` (320 ms);
- sure (P >= ``EARLY_THRESHOLD``, 0.9) at the first: the turn ends at ``EARLY_CHECK_MS``;
  complete (P >= 0.5) at the second: it ends at ``CHECK_MS``;
- not complete: the turn stays open; it ends after ``FALLBACK_MS`` of quiet if nothing follows,
  and new judgements are made at the next pause if the user goes on.

Measured on 2026-12-04 (logs in ``local/results/``): even an instant hand-over answers only
~100 ms sooner than Google's detector (``probe_manual_turn``: p50 930 / 860 ms against 1055 /
906), so the wait is mostly Google's own. The gain that matters is that a pause to think no
longer hands the turn over (``ab_turn_end``, 4 runs each: cut in on 7 of 48 paused sentences
against 21 of 48).
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .whisper_features import log_mel

log = logging.getLogger(__name__)

MODEL_NAME = "smart-turn-v3.2-cpu.onnx"
MODEL_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"  # pinned with MODEL_SHA256
MODEL_URL = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{MODEL_REVISION}/{MODEL_NAME}"
MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cadence"


def model_path() -> Path:
    """Where the model is read from: ``CADENCE_SMART_TURN``, else a source checkout's ``models/``
    when it holds one, else the user cache (``~/.cache/cadence``) that ``fetch_model`` fills."""
    explicit = os.environ.get("CADENCE_SMART_TURN")
    if explicit:
        return Path(explicit)
    checkout = Path(__file__).resolve().parents[3] / "models" / MODEL_NAME
    return checkout if checkout.is_file() else CACHE / MODEL_NAME


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_model(url: str = MODEL_URL) -> Path:
    """Download the model once into the cache (8.7 MB), checked against its pinned sha256; a
    cached copy that no longer matches (cut, tampered with) is fetched again."""
    target = model_path()
    ours = target.parent == CACHE  # a path the user gave, or a checkout's, is theirs to keep
    if target.is_file() and (not ours or _sha256(target) == MODEL_SHA256):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading Smart Turn (8.7 MB) to %s", target)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("the downloaded Smart Turn model does not match its pinned sha256")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as part:
        part.write(data)
    Path(part.name).replace(target)  # atomic: a cut download never leaves a broken model
    return target


SAMPLE_RATE = 16000
MAX_SAMPLES = 8 * SAMPLE_RATE  # the model hears the last 8 s
# Not shorter: a comma's pause is ~200 ms, Smart Turn calls a complete first clause done
# ("Türkiye'nin başkenti neresidir, biliyor musun?" P 0.89 at the comma), and Google does not
# drop an answer it has begun when a new activityStart follows (measured 2026-12-04: at 160 ms
# 7 of 8 comma sentences were answered half-way).
CHECK_MS = int(os.environ.get("CADENCE_TURN_CHECK_MS", "320"))
THRESHOLD = 0.5  # the model's own cut: probability that the turn is complete
# A sure call ends the turn sooner: P at least EARLY_THRESHOLD after EARLY_CHECK_MS of quiet.
# Commas scored up to 0.91 at the early check and finished lines 0.95 to 0.99 (EVALUATION.md),
# so 0.95 keeps the gain with a margin; a comma waits for CHECK_MS. EARLY_CHECK_MS >= CHECK_MS
# turns the early check off.
EARLY_CHECK_MS = int(os.environ.get("CADENCE_TURN_EARLY_MS", "200"))
EARLY_THRESHOLD = 0.95
JUDGE_LEAD_MS = 64  # the model's ~45 ms run, done before the pause is long enough to end on
FALLBACK_MS = int(os.environ.get("CADENCE_TURN_FALLBACK_MS", "1200"))

Judge = Callable[[np.ndarray], float]  # float32 samples in [-1, 1] -> P(turn complete)


@dataclass(frozen=True, slots=True)
class Verdict:
    end: bool
    reason: str = ""  # "smart" (the model said complete) or "silence" (the fallback)
    probability: float | None = None


class TurnTaker:
    """Collects one user turn and decides, at each pause, whether it is over."""

    def __init__(
        self,
        judge: Judge,
        *,
        check_ms: int = CHECK_MS,
        fallback_ms: int = FALLBACK_MS,
        early_ms: int = EARLY_CHECK_MS,
    ) -> None:
        self._judge = judge
        self._fallback_ms = fallback_ms
        # (quiet ms, threshold) of each judgement a pause gets, in order
        self._checks = [(check_ms, THRESHOLD)]
        if early_ms < check_ms:
            self._checks.insert(0, (early_ms, EARLY_THRESHOLD))
        self._audio = bytearray()
        self._judged = 0  # judgements made in this pause
        self._pause_probability: float | None = None  # the latest judgement of this pause
        self.last_probability: float | None = None

    def start(self, audio: list[bytes]) -> None:
        self._audio = bytearray(b"".join(audio))
        self._judged = 0
        self._pause_probability = None
        self.last_probability = None

    def add(self, audio: list[bytes]) -> None:
        self._audio.extend(b"".join(audio))
        overflow = len(self._audio) - MAX_SAMPLES * 2
        if overflow > 0:
            del self._audio[:overflow]

    def needs_judgement(self, quiet_ms: int) -> bool:
        if quiet_ms == 0:
            # the user goes on: the next pause gets its own judgements
            self._judged, self._pause_probability = 0, None
        if self._judged >= len(self._checks):
            return False
        # judged a little early, so the verdict is ready when the pause reaches the check
        return quiet_ms >= self._checks[self._judged][0] - JUDGE_LEAD_MS

    def judge(self) -> float:
        """The model's call on the turn so far (blocking, ~45 ms: run it off the event loop)."""
        samples = np.frombuffer(bytes(self._audio), dtype=np.int16).astype(np.float32) / 32768
        self.last_probability = float(self._judge(samples))
        return self.last_probability

    def decide(self, quiet_ms: int, probability: float | None) -> Verdict:
        """``probability`` is the judgement just made for this pause, or None."""
        if probability is not None:
            self._judged, self._pause_probability = self._judged + 1, probability
        if self._pause_probability is not None:
            check_ms, threshold = self._checks[self._judged - 1]
            if self._pause_probability >= threshold and quiet_ms >= check_ms:
                return Verdict(True, "smart", self._pause_probability)
        if quiet_ms >= self._fallback_ms:
            return Verdict(True, "silence", self.last_probability)
        return Verdict(False, probability=probability)


class SmartTurn:
    """The ONNX model and Whisper's log-mel features (``whisper_features``, numpy only)."""

    def __init__(self, path: Path | None = None) -> None:  # pragma: no cover - loads the model
        import onnxruntime as ort  # type: ignore[import-untyped]

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 2  # light on a loaded Mac; ~45 ms a call
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path or model_path()), sess_options=options)

    def __call__(self, samples: np.ndarray) -> float:  # pragma: no cover - runs the model
        samples = samples[-MAX_SAMPLES:]
        if len(samples) < MAX_SAMPLES:  # padding goes in front: the speech ends the window
            samples = np.concatenate([np.zeros(MAX_SAMPLES - len(samples), np.float32), samples])
        output = self._session.run(None, {"input_features": log_mel(samples)})[0]
        return float(np.asarray(output).ravel()[0])


def available() -> bool:
    return model_path().is_file()
