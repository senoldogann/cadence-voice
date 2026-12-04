"""Write the 5 benchmark sentences as listening WAVs (mono, native sample rate) for canora / pocket-tr / supertonic3.

    <venv>/bin/python gen_natural_A.py canora|pocket|supertonic [voice ...]

Files: ./voice-samples/<voice>_ilk-ses-<ms>ms_<NN>.wav, where <ms> = round(first_audio_s*1000) of
sentence NN in the EXISTING measurement /tmp/cadence-tts-venv/results/<voice>.json (nothing is re-measured here).
Run in the per-model venv: b-canora, b-pocket, b-supertonic.  HF_HUB_OFFLINE=1 is fine (models are cached).
"""

import importlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import SENTENCES

OUT = "voice-samples"
RES = "/tmp/cadence-tts-venv/results"
DEFAULT = {
    "canora": ["elif", "emre"],
    "pocket": ["female_1", "female_2", "male_1"],
    "supertonic": ["F1", "M1"],
}
PREFIX = {"canora": "canora-", "pocket": "pockettr-", "supertonic": "supertonic3-"}


def save(voice_name, i, audio, sr):
    fa = json.load(open(f"{RES}/{voice_name}.json"))["sentences"][i - 1]["first_audio_s"]
    path = f"{OUT}/{voice_name}_ilk-ses-{round(fa * 1000)}ms_{i:02d}.wav"
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    sf.write(path, audio, sr, subtype="PCM_16")
    print(
        f"{voice_name} {i:02d} {len(audio) / sr:5.2f}s sr={sr} -> {os.path.basename(path)}",
        flush=True,
    )


def canora(voices):
    import torch
    from huggingface_hub import hf_hub_download
    from kokoro import KModel

    repo = "empiriolabsai/canora-turkish"
    sys.path.insert(0, os.path.dirname(hf_hub_download(repo, "g2p_tr.py")))
    g2p = importlib.import_module("g2p_tr").TurkishG2P()
    model = KModel(
        repo_id=repo,
        config=hf_hub_download(repo, "config.json"),
        model=hf_hub_download(repo, "canora-turkish.pth"),
    ).eval()
    for v in voices:
        voice = torch.load(hf_hub_download(repo, f"voices/{v}.pt"), weights_only=True)
        for i, text in enumerate(SENTENCES, 1):
            ph, _ = g2p(text)
            with torch.no_grad():
                audio = model(ph, voice[len(ph) - 1], 1.0)
            save(f"{PREFIX['canora']}{v}", i, audio.numpy(), 24000)


def pocket(voices):
    from pocket_tts_turkish import TurkishTTS

    tts = TurkishTTS.from_pretrained()
    for v in voices:
        for i, text in enumerate(SENTENCES, 1):
            audio = tts.generate(text, voice=v, seed=0)
            save(f"{PREFIX['pocket']}{v}", i, audio, tts.sample_rate)


def supertonic(voices):
    from supertonic import TTS

    tts = TTS(model="supertonic-3", auto_download=False)
    for v in voices:
        style = tts.get_voice_style(v)
        for i, text in enumerate(SENTENCES, 1):
            wav, _dur = tts.synthesize(text, voice_style=style, lang="tr")
            save(f"{PREFIX['supertonic']}{v}", i, wav, tts.sample_rate)


if __name__ == "__main__":
    kind = sys.argv[1]
    voices = sys.argv[2:] or DEFAULT[kind]
    os.makedirs(OUT, exist_ok=True)
    print(
        "vm.loadavg",
        subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip(),
        flush=True,
    )
    t0 = time.time()
    {"canora": canora, "pocket": pocket, "supertonic": supertonic}[kind](voices)
    print(f"done in {time.time() - t0:.1f}s", flush=True)
