"""Chatterbox Multilingual v3 via mlx-audio (Apple GPU). Whole-utterance API (no streaming).
Needs a reference clip (the HF repo ships no conds.safetensors): REF=/path/ref.wav (Turkish speech, ~10 s)."""

import os
import sys
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import run

MODEL = os.environ.get("MODEL", "mlx-community/chatterbox-multilingual-v3")
REF = os.environ["REF"]


def load():
    from mlx_audio.tts.utils import load_model

    m = load_model(MODEL)
    wav, sr = sf.read(REF, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    tsr = m.sample_rate
    if sr != tsr:
        wav = np.interp(
            np.linspace(0, len(wav) - 1, int(len(wav) * tsr / sr)), np.arange(len(wav)), wav
        ).astype("float32")
    return m, mx.array(wav)


def synth(state, text):
    m, ref = state
    t0 = time.perf_counter()
    chunks = []
    for r in m.generate(text=text, lang_code="tr", ref_audio=ref, verbose=False):
        a = np.array(r.audio, dtype="float32").reshape(-1)
        chunks.append(a)
    mx.eval()
    tot = time.perf_counter() - t0
    return tot, tot, np.concatenate(chunks), m.sample_rate


run("chatterbox-mlx", load, synth)
