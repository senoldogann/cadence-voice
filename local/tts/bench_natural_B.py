"""Natural-voice candidates B: voice-cloning / large local models, run through bench_common.run.

Env: KIND=chatterbox|voxcpm2|fish  NAME=<result name>  MODEL=<HF id>
     REF=<wav>  (optional for voxcpm2/fish)  REF_TEXT=<transcript of REF>  REPEATS=3
     VOX_MODE=ref|prompt   voxcpm2: `ref` = ref_audio only, `prompt` = prompt_audio + prompt_text (continuation)
Whole-sentence APIs: first_audio == total (no streaming reached through mlx-audio for these classes).
Run through run_locked.sh, with SAMPLES=/tmp/cadence-b-samples.
"""

import os
import sys
import time

import mlx.core as mx
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import run

KIND = os.environ["KIND"]
NAME = os.environ["NAME"]
MODEL = os.environ["MODEL"]
REF = os.environ.get("REF") or None
REF_TEXT = os.environ.get("REF_TEXT") or None
REPEATS = int(os.environ.get("REPEATS", "3"))
VOX_MODE = os.environ.get("VOX_MODE", "ref")


def _ref_array(sr_target):
    wav, sr = sf.read(REF, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if sr != sr_target:
        wav = np.interp(
            np.linspace(0, len(wav) - 1, int(len(wav) * sr_target / sr)), np.arange(len(wav)), wav
        ).astype("float32")
    return mx.array(wav)


def load():
    from mlx_audio.tts.utils import load_model

    m = load_model(MODEL)
    ref = _ref_array(m.sample_rate) if REF else None
    return m, ref


def _collect(gen):
    chunks, _first_t = [], None
    for r in gen:
        chunks.append(np.array(r.audio, dtype="float32").reshape(-1))
    return np.concatenate(chunks)


def synth(state, text):
    m, ref = state
    t0 = time.perf_counter()
    if KIND == "chatterbox":
        audio = _collect(m.generate(text=text, lang_code="tr", ref_audio=ref, verbose=False))
    elif KIND == "voxcpm2":
        kw = {}
        if ref is not None and VOX_MODE == "prompt":
            kw = {"prompt_audio": ref, "prompt_text": REF_TEXT}
        elif ref is not None:
            kw = {"ref_audio": ref}
        audio = _collect(m.generate(text=text, inference_timesteps=7, cfg_value=2.0, **kw))
    elif KIND == "omnivoice":
        kw = {"ref_audio": REF, "ref_text": REF_TEXT} if REF else {}
        audio = _collect(m.generate(text=text, language="tr", **kw))
    elif KIND == "fish":
        # real streaming: first chunk after STREAM_S seconds of generated audio
        kw = {"ref_audio": ref, "ref_text": REF_TEXT} if ref is not None else {}
        chunks, first = [], None
        for r in m.generate(
            text=text,
            stream=True,
            streaming_interval=float(os.environ.get("STREAM_S", "0.5")),
            **kw,
        ):
            chunks.append(np.array(r.audio, dtype="float32").reshape(-1))
            if first is None:
                mx.eval(r.audio)
                first = time.perf_counter() - t0
        tot = time.perf_counter() - t0
        return first, tot, np.concatenate(chunks), m.sample_rate
    else:
        raise SystemExit(f"unknown KIND {KIND}")
    mx.eval()
    tot = time.perf_counter() - t0
    return tot, tot, audio, m.sample_rate


run(NAME, load, synth, repeats=REPEATS)
