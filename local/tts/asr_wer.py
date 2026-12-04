"""ASR round-trip: transcribe each WAV with mlx-whisper large-v3-turbo (language tr) and report WER vs the sentence.
Catches garbage/mispronunciation, does NOT measure naturalness. Run inside the asr venv (mlx-whisper, jiwer)."""

import glob
import json
import os
import re
import sys

import jiwer
import mlx_whisper

sys.path.insert(0, os.path.dirname(__file__))
SENT = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Hmm, bunu duyduğuma çok üzüldüm, umarım yakında daha iyi olur.",
    "Siparişin kargoya verildi, on iki aralıkta elinde olur.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]
SAMPLES = os.path.expanduser("~/workspace/cadence-samples/tts")
NUM = {"3": "üç", "12": "on iki"}


def norm(s):
    s = re.sub(
        r"\b3(?=[a-zçğıöşü])", "üç", s.replace("'", "").replace("\u2019", "")
    )  # 3'te -> üçte
    s = s.replace("I", "ı").replace("İ", "i").lower()
    s = s.replace("'", "").replace("’", "")  # Aralık'ta -> aralıkta
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(NUM.get(w, w) for w in s.split())


RES = "/tmp/cadence-tts-venv/results/asr_wer.json"
res = json.load(open(RES)) if os.path.exists(RES) else {}
if sys.argv[1:2] == [
    "--rescore"
]:  # recompute WER from the stored transcripts with the current normaliser
    for n, v in res.items():
        refs = [norm(SENT[p["i"] - 1]) for p in v["per_sentence"]]
        hyps = [norm(p["hyp"]) for p in v["per_sentence"]]
        for p, r, h in zip(v["per_sentence"], refs, hyps, strict=False):
            p["wer"] = round(jiwer.wer(r, h), 3)
        v["wer_pooled"] = round(jiwer.wer(refs, hyps), 3)
        print(n, v["wer_pooled"], [p["wer"] for p in v["per_sentence"]])
    json.dump(res, open(RES, "w"), ensure_ascii=False, indent=1)
    sys.exit(0)
names = sys.argv[1:] or sorted(
    os.path.basename(d) for d in glob.glob(f"{SAMPLES}/*") if os.path.isdir(d)
)
for n in names:
    refs, hyps, per = [], [], []
    for i, ref in enumerate(SENT, 1):
        p = f"{SAMPLES}/{n}/{i:02d}.wav"
        if not os.path.exists(p):
            continue
        h = mlx_whisper.transcribe(
            p, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="tr", verbose=None
        )["text"].strip()
        r, hh = norm(ref), norm(h)
        refs.append(r)
        hyps.append(hh)
        per.append({"i": i, "hyp": h, "wer": round(jiwer.wer(r, hh), 3)})
    if refs:
        res[n] = {"wer_pooled": round(jiwer.wer(refs, hyps), 3), "per_sentence": per}
    print(
        n,
        res.get(n, {}).get("wer_pooled"),
        [p["wer"] for p in res.get(n, {}).get("per_sentence", [])],
        flush=True,
    )
json.dump(
    res, open("/tmp/cadence-tts-venv/results/asr_wer.json", "w"), ensure_ascii=False, indent=1
)
