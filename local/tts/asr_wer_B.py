"""ASR round trip for the B candidates: samples in $SAMPLES/<name>/NN.wav (bench_natural_B.py output).

    /tmp/cadence-tts-venv/asr/bin/python asr_wer_B.py <name> [<name> ...]

Same model (mlx-whisper large-v3-turbo, tr) and normaliser as asr_wer_dir.py; merges into
/tmp/cadence-tts-venv/results/asr_wer_natural_B.json. Catches garbage / mispronunciation, NOT naturalness.
"""

import json
import os
import re
import sys

import jiwer
import mlx_whisper
import soundfile as sf

SENT = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Hmm, bunu duyduğuma çok üzüldüm, umarım yakında daha iyi olur.",
    "Siparişin kargoya verildi, on iki aralıkta elinde olur.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]
SAMPLES = os.environ.get("SAMPLES", "/tmp/cadence-b-samples")
NUM = {"3": "üç", "12": "on iki"}
OUT = "/tmp/cadence-tts-venv/results/asr_wer_natural_B.json"


def norm(s):
    s = re.sub(r"\b3(?=[a-zçğıöşü])", "üç", s.replace("'", "").replace("’", ""))
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(NUM.get(w, w) for w in s.split())


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for n in sys.argv[1:]:
    refs, hyps, per = [], [], []
    for i, ref in enumerate(SENT, 1):
        p = f"{SAMPLES}/{n}/{i:02d}.wav"
        if not os.path.exists(p):
            continue
        w, sr = sf.read(p, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        if sr != 16000:  # whisper wants 16 kHz
            import numpy as np

            w = np.interp(
                np.linspace(0, len(w) - 1, int(len(w) * 16000 / sr)), np.arange(len(w)), w
            ).astype("float32")
        txt = mlx_whisper.transcribe(
            w, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="tr"
        )["text"].strip()
        refs.append(norm(ref))
        hyps.append(norm(txt))
        per.append({"i": i, "hyp": txt, "wer": round(jiwer.wer(norm(ref), norm(txt)), 3)})
    if refs:
        res[n] = {"wer": round(jiwer.wer(refs, hyps), 3), "per_sentence": per}
        print(n, "WER", res[n]["wer"], [p["wer"] for p in per])
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
