"""Piper tr_TR dfki medium (ONNX, CPU). Streams per sentence chunk via PiperVoice.synthesize."""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import run

VOICE = os.environ.get("VOICE", "/tmp/cadence-tts-venv/dl/piper/tr_TR-dfki-medium.onnx")


def load():
    from piper import PiperVoice

    return PiperVoice.load(VOICE)


def synth(v, text):
    t0 = time.perf_counter()
    first = None
    parts = []
    sr = v.config.sample_rate
    for ch in v.synthesize(text):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(
            ch.audio_float_array
            if hasattr(ch, "audio_float_array")
            else np.frombuffer(ch.audio_int16_bytes, dtype="int16").astype("float32") / 32768
        )
        sr = getattr(ch, "sample_rate", sr)
    tot = time.perf_counter() - t0
    return first, tot, np.concatenate(parts).astype("float32"), sr


run("piper-dfki", load, synth)
