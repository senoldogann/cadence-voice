"""Shared Turkish TTS benchmark harness. Each candidate file calls run(name, load, synth).

load()   -> state (cold model load, timed)
synth(state, text) -> (first_audio_s, total_s, samples float32 mono ndarray, sample_rate)
    first_audio_s = time from the call to the first audio sample the API hands back
    (streaming API) or == total_s (whole-sentence API).

Run it through run_locked.sh: that waits for a quiet load average and takes the
cross-process lock /tmp/cadence-bench.lock around the whole timing run.
Output: WAVs in $SAMPLES/<name>/NN.wav and JSON in /tmp/cadence-tts-venv/results/<name>.json
"""

import json
import os
import statistics
import subprocess
import threading
import time

import soundfile as sf

SENTENCES = [
    "Merhaba, nasılsın bugün?",
    "Yarınki toplantını takvime ekledim, saat üçte başlıyor.",
    "Hmm, bunu duyduğuma çok üzüldüm, umarım yakında daha iyi olur.",
    "Siparişin kargoya verildi, on iki aralıkta elinde olur.",
    "Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.",
]
SAMPLES = os.path.expanduser(os.environ.get("SAMPLES", "~/workspace/cadence-samples/tts"))
RESULTS = "/tmp/cadence-tts-venv/results"


class RssSampler(threading.Thread):
    """Peak RSS of this process, sampled with `ps -o rss=` every 100 ms."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_kb = 0
        self.stop = False

    def run(self):
        pid = str(os.getpid())
        while not self.stop:
            try:
                kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pid]).split()[0])
                self.peak_kb = max(self.peak_kb, kb)
            except Exception:
                pass
            time.sleep(0.1)


def run(name, load, synth, repeats=3):
    os.makedirs(f"{SAMPLES}/{name}", exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    loadavg = subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip()
    rss = RssSampler()
    rss.start()
    t0 = time.perf_counter()
    state = load()
    load_s = time.perf_counter() - t0
    out = {"name": name, "loadavg_before": loadavg, "load_s": round(load_s, 2), "sentences": []}

    # first call = cold synth (graph compile / lazy init), reported separately, not in the medians
    first = synth(state, SENTENCES[0])
    out["first_call_s"] = round(first[1], 3)

    for i, text in enumerate(SENTENCES, 1):
        fa, tot, audio, sr = synth(state, text)
        dur = len(audio) / sr
        sf.write(f"{SAMPLES}/{name}/{i:02d}.wav", audio, sr)
        out["sentences"].append(
            {
                "i": i,
                "first_audio_s": round(fa, 3),
                "total_s": round(tot, 3),
                "audio_s": round(dur, 2),
                "rtf": round(tot / dur, 3) if dur else None,
                "sr": sr,
            }
        )

    ttfa = {}
    for label, idx in (("short", 0), ("long", len(SENTENCES) - 1)):
        runs = [synth(state, SENTENCES[idx])[0] for _ in range(repeats)]
        ttfa[label] = {
            "runs_ms": [round(r * 1000) for r in runs],
            "median_ms": round(statistics.median(runs) * 1000),
        }
    out["ttfa"] = ttfa
    out["rtf_median"] = round(statistics.median(s["rtf"] for s in out["sentences"] if s["rtf"]), 3)
    rss.stop = True
    time.sleep(0.15)
    out["peak_rss_mb"] = round(rss.peak_kb / 1024)
    out["loadavg_after"] = subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip()
    json.dump(out, open(f"{RESULTS}/{name}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "sentences"}, ensure_ascii=False))
    print("rtf per sentence:", [s["rtf"] for s in out["sentences"]])
