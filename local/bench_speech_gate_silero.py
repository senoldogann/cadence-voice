"""Bench of the speech gate (cadence.local.speech_gate, real Silero VAD) on recorded clips: does a
cough, a click or a knock open it, and how soon does a real voice open it?

    nice -n 19 .venv/bin/python local/bench_speech_gate_silero.py /tmp/cadence-gate/clips

Clips: 16 kHz mono 16-bit wav named <kind>_<anything>.wav; kind "speech" must open the gate,
every other kind must not. Each clip is fed in 20 ms page frames at a loud (peak frame RMS
0.25) and a quiet (0.06) microphone level, once as if Dot were speaking and once silent. Latency
is counted from the first frame louder than 0.015 RMS. Used 2026-12-03 with ESC-50 clips
(github.com/karolpiczak/ESC-50, CC BY-NC, not kept in the repo) and the two FLEURS Turkish
references in workspace/cadence-samples/ref.
"""

from __future__ import annotations

import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from cadence.local.speech_gate import SpeechGate

PAGE_FRAME = 320  # samples: what the page sends every 20 ms


def read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32)


def scaled(x: np.ndarray, peak: float) -> np.ndarray:
    frames = x[: len(x) // PAGE_FRAME * PAGE_FRAME].reshape(-1, PAGE_FRAME) / 32768
    top = float(np.sqrt((frames**2).mean(axis=1)).max()) or 1.0
    return np.clip(x * peak / top, -32768, 32767).astype(np.int16)


def opens_after_ms(samples: np.ndarray, *, dot_speaking: bool) -> float | None:
    gate = SpeechGate()
    first = None
    for i in range(0, len(samples) - PAGE_FRAME, PAGE_FRAME):
        frame = samples[i : i + PAGE_FRAME]
        if first is None and np.sqrt((frame.astype(np.float32) ** 2).mean()) / 32768 >= 0.015:
            first = i
        if gate.feed(frame.tobytes(), dot_speaking=dot_speaking).opened:
            return (i + PAGE_FRAME - (first or 0)) / 16
    return None


def main() -> int:
    clips = sorted(p for d in sys.argv[1:] for p in Path(d).glob("*.wav"))
    wrong = 0
    for dot_speaking in (True, False):
        opened: dict[str, list[float]] = defaultdict(list)
        total: dict[str, int] = defaultdict(int)
        for path in clips:
            kind = path.name.split("_")[0]
            for level, peak in (("loud", 0.25), ("quiet", 0.06)):
                key = f"{kind} ({level})"
                total[key] += 1
                after = opens_after_ms(scaled(read(path), peak), dot_speaking=dot_speaking)
                if after is not None:
                    opened[key].append(after)
                if (after is not None) != (kind == "speech"):
                    wrong += 1
        print("\nwhile Dot speaks:" if dot_speaking else "\nwhile Dot is silent:")
        for key in sorted(total):
            times = sorted(opened[key])
            median = (
                f", median {times[len(times) // 2]:.0f} ms after the sound began" if times else ""
            )
            print(f"  {key:22} opened {len(times)}/{total[key]}{median}")
    print(f"\nwrong decisions: {wrong}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
