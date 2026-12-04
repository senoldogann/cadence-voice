"""ASR round trip for the listening WAVs in ./voice-samples (same normaliser and model as asr_wer.py).

    /tmp/cadence-tts-venv/asr/bin/python asr_wer_dir.py <voice> [<voice> ...]

Reads <voice>_ilk-ses-*ms_NN.wav, prints WER per voice, writes /tmp/cadence-tts-venv/results/asr_wer_natural_A.json.
Catches garbage / mispronunciation, does NOT measure naturalness.
"""

import glob
import json
import os
import re
import sys

import jiwer
import mlx_whisper

SENT = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Hmm, bunu duyduğuma çok üzüldüm, umarım yakında daha iyi olur.",
    "Siparişin kargoya verildi, on iki aralıkta elinde olur.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]
DIR = "voice-samples"
NUM = {"3": "üç", "12": "on iki"}
OUT = "/tmp/cadence-tts-venv/results/asr_wer_natural_A.json"


def norm(s):
    s = re.sub(r"\b3(?=[a-zçğıöşü])", "üç", s.replace("'", "").replace("’", ""))
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(NUM.get(w, w) for w in s.split())


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for n in sys.argv[1:]:
    refs, hyps, per = [], [], []
    for i, ref in enumerate(SENT, 1):
        files = glob.glob(f"{DIR}/{n}_ilk-ses-*ms_{i:02d}.wav")
        if len(files) != 1:
            print(n, i, "files:", files)
            continue
        h = mlx_whisper.transcribe(
            files[0],
            path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
            language="tr",
            verbose=None,
        )["text"].strip()
        r, hh = norm(ref), norm(h)
        refs.append(r)
        hyps.append(hh)
        per.append({"i": i, "hyp": h, "wer": round(jiwer.wer(r, hh), 3)})
    if refs:
        res[n] = {"wer_pooled": round(jiwer.wer(refs, hyps), 3), "per_sentence": per}
        print(n, res[n]["wer_pooled"], [p["wer"] for p in per], flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
