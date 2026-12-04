"""Drives apple_tts (built from apple_tts.swift): per sentence 4 renders in one process (1 cold + 3 warm)."""

import json
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_common import RESULTS, SAMPLES, SENTENCES

VOICE = os.environ.get("VOICE", "-")
out = {
    "name": "apple-yelda",
    "loadavg_before": subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip(),
    "sentences": [],
}
os.makedirs(f"{SAMPLES}/apple", exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)
rows = {}
peak = 0
for i, t in enumerate(SENTENCES, 1):
    o = subprocess.check_output(
        ["/tmp/apple_tts", "say", VOICE, f"{SAMPLES}/apple/{i:02d}.wav", t, "4"]
    ).decode()
    runs = [dict(re.findall(r"(\w+)=([\d.]+)", l)) for l in o.splitlines() if l.startswith("run")]
    peak = max(peak, float(re.search(r"peak_rss_mb=([\d.]+)", o).group(1)))
    rows[i] = runs
    warm = runs[1:]
    out["sentences"].append(
        {
            "i": i,
            "cold_first_ms": float(runs[0]["first_buffer_ms"]),
            "warm_first_ms": [float(r["first_buffer_ms"]) for r in warm],
            "warm_total_ms": [float(r["total_ms"]) for r in warm],
            "audio_s": float(runs[0]["audio_s"]),
            "rtf_warm": statistics.median(float(r["rtf"]) for r in warm),
        }
    )
for label, idx in (("short", 1), ("long", 5)):
    out.setdefault("ttfa", {})[label] = {
        "runs_ms": [round(float(r["first_buffer_ms"])) for r in rows[idx][1:]],
        "median_ms": round(statistics.median(float(r["first_buffer_ms"]) for r in rows[idx][1:])),
    }
out["load_s"] = round(
    statistics.median(float(rows[i][0]["first_buffer_ms"]) for i in rows) / 1000, 3
)  # cold = first render in a fresh process
out["rtf_median"] = round(statistics.median(s["rtf_warm"] for s in out["sentences"]), 3)
out["peak_rss_mb"] = round(peak)
out["loadavg_after"] = subprocess.check_output(["sysctl", "-n", "vm.loadavg"]).decode().strip()
json.dump(out, open(f"{RESULTS}/apple-yelda.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "sentences"}))
print("cold first-buffer ms per sentence:", [s["cold_first_ms"] for s in out["sentences"]])
