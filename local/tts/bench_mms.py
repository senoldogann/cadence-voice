"""facebook/mms-tts-tur (VITS, transformers, CPU or MPS via DEVICE). Whole-utterance, no streaming."""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import run

DEV = os.environ.get("DEVICE", "cpu")


def load():
    from transformers import AutoTokenizer, VitsModel

    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-tur")
    m = VitsModel.from_pretrained("facebook/mms-tts-tur").to(DEV).eval()
    return tok, m


def synth(s, text):
    tok, m = s
    t0 = time.perf_counter()
    with torch.no_grad():
        ids = tok(text.lower(), return_tensors="pt").to(DEV)
        w = m(**ids).waveform[0].float().cpu().numpy()
    tot = time.perf_counter() - t0
    return tot, tot, w, m.config.sampling_rate


run("mms-tts-tur", load, synth)
