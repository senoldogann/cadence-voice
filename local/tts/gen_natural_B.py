"""Copy the B samples to ./voice-samples as <voice>_ilk-ses-<ms>ms_<NN>.wav (mono 16-bit, native rate).

    python3 gen_natural_B.py <name> [<name> ...]

<ms> = first_audio_s of that sentence from /tmp/cadence-tts-venv/results/<name>.json (whole-sentence
models: total synthesis time; streaming models: time to the first chunk). Source WAVs: $SAMPLES/<name>/NN.wav.
"""

import glob
import json
import os
import sys

import soundfile as sf

SAMPLES = os.environ.get("SAMPLES", "/tmp/cadence-b-samples")
RES = "/tmp/cadence-tts-venv/results"
DEST = "voice-samples"
os.makedirs(DEST, exist_ok=True)
for name in sys.argv[1:]:
    d = json.load(open(f"{RES}/{name}.json"))
    for old in glob.glob(f"{DEST}/{name}_ilk-ses-*ms_??.wav"):  # re-run: replace, never duplicate
        os.remove(old)
    for s in d["sentences"]:
        src = f"{SAMPLES}/{name}/{s['i']:02d}.wav"
        w, sr = sf.read(src, dtype="float32")
        out = f"{DEST}/{name}_ilk-ses-{round(s['first_audio_s'] * 1000)}ms_{s['i']:02d}.wav"
        sf.write(out, w, sr, subtype="PCM_16")
    print(name, "->", len(d["sentences"]), "files")
