"""Coqui XTTS-v2 (idiap coqui-tts fork) with a built-in studio speaker, Turkish, inference_stream (CPU or DEVICE)."""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import run

DEV = os.environ.get("DEVICE", "cpu")
SPK = os.environ.get("SPEAKER", "Claribel Dervla")


def load():
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    d = os.environ.get("XTTS_DIR") or snapshot_download(
        "coqui/XTTS-v2"
    )  # a writable copy: load_checkpoint rewrites model.pth
    cfg = XttsConfig()
    cfg.load_json(f"{d}/config.json")
    m = Xtts.init_from_config(cfg)
    m.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False)
    m.to(DEV).eval()
    lat, emb = (
        m.speaker_manager.speakers[SPK].values()
        if isinstance(m.speaker_manager.speakers[SPK], dict)
        else m.speaker_manager.speakers[SPK]
    )
    return m, lat, emb


def synth(s, text):
    m, lat, emb = s
    t0 = time.perf_counter()
    first = None
    parts = []
    with torch.no_grad():
        for ch in m.inference_stream(
            text, "tr", lat, emb, stream_chunk_size=20, enable_text_splitting=False
        ):
            if first is None:
                first = time.perf_counter() - t0
            parts.append(ch.float().cpu().numpy().reshape(-1))
    tot = time.perf_counter() - t0
    return first, tot, np.concatenate(parts), 24000


run("xtts-v2", load, synth)
