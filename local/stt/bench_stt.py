#!/usr/bin/env python3
"""Benchmark local speech-to-text for Turkish: Apple DictationTranscriber helper (stdlib only) and mlx-whisper.

  python3 bench_stt.py apple   [--mode natural|finalize|cycle] [--frequent] [--repeats 3] [--limit N]
  uv run --with mlx-whisper python bench_stt.py whisper [--repeats 3] [--limit N]

Test audio: >= 12 Turkish sentences made with `say` (Yelda, the only tr_TR voice on this Mac), converted to 16 kHz mono
s16le, leading/trailing silence trimmed, then 200 ms digital silence in front and 250 ms behind. Clean synthetic
speech: it says nothing about a real microphone.

Apple: one long-lived cadence_stt process gets all utterances in REAL TIME (20 ms blocks paced by the clock) and silence
keeps flowing between them (no EOF). Per utterance, from the LAST SPEECH SAMPLE fed (write time of the 20 ms block that
holds it): first volatile result whose text equals the final text ("first complete partial"), and the final result.
Whisper: the whole utterance (speech + 250 ms silence) is passed at once, warm; latency = the transcribe() call.

The cross-process lock /tmp/cadence-bench.lock (mkdir) is held while timing; the 1-min load average must be <= 6.
"""

import argparse
import contextlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = "/tmp/cadence-bench.lock"
RATE, BLOCK = 16000, 320  # samples per second, samples per 20 ms block
LEAD_MS, TAIL_MS = 200, 250
SENTENCES = [
    "Merhaba, bugün hava çok güzel.",
    "Yarın saat kaçta toplantım var?",
    "Lütfen bana en yakın eczanenin nerede olduğunu söyler misin?",
    "Şu anda ofisteyim ve öğleden sonra üç buçukta seninle konuşabilirim.",
    "Toplantıyı 15 Aralık 2026 tarihine ertelemek istiyorum.",
    "Sepetimde 12 ürün var ve toplam tutar 349 lira.",
    "Çocuklar için şöyle bir çorba ve ızgara köfte yaptık, üstüne de tatlı olarak sütlaç yedik.",
    "İstanbul'dan Ankara'ya giden son tren ne zaman kalkıyor?",
    "Çığlık atan öğrenciler şaşkınlıkla güneşe baktı.",
    "Telefonumun şarjı bitmek üzere, lütfen beni yarın sabah yedide uyandır.",
    "Bugün hangi filmleri izleyebiliriz?",
    "Annem akşam yemeği için Kayseri'den gelen mantıyı pişirdi ve hepimiz çok mutlu olduk.",
    "Alarmı sabah altıya kur.",
    "Dün gece 23 kişi toplantıya katıldı ve sonuçlar çok iyiydi.",
    "Bana yarınki hava durumunu ve trafik bilgisini söyler misin lütfen?",
]

# ---------- text: Turkish normalisation and word error rate ----------
ONES = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]


def num_words(n):
    if n == 0:
        return ["sıfır"]
    out = []
    if n >= 1000:
        if n // 1000 > 1:
            out += num_words(n // 1000)
        out.append("bin")
        n %= 1000
    if n >= 100:
        if n // 100 > 1:
            out.append(ONES[n // 100])
        out.append("yüz")
        n %= 100
    if n >= 10:
        out.append(TENS[n // 10])
        n %= 10
    if n:
        out.append(ONES[n])
    return out


def normalize(text):
    """Turkish lower-casing (I->ı, İ->i), punctuation stripped, digits spelled out, as a list of words."""
    s = text.replace("I", "ı").replace("İ", "i").lower()
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^\w\s]|_", " ", s)
    words = []
    for w in s.split():
        words += num_words(int(w)) if w.isdigit() and len(w) < 7 else [w]
    return words


def edits(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def pct(values, p):
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def stats(values):
    return {
        "n": len(values),
        "p50": pct(values, 50),
        "p95": pct(values, 95),
        "worst": max(values) if values else None,
    }


# ---------- audio ----------
def synth(workdir, limit):
    """[(text, pcm bytes)]: say -> afconvert 16 kHz mono s16le -> trimmed -> 200 ms lead + 250 ms tail of zeros."""
    out = []
    for i, text in enumerate(SENTENCES[:limit]):
        aiff, wav = f"{workdir}/s{i}.aiff", f"{workdir}/s{i}.wav"
        subprocess.run(["say", "-v", "Yelda", "-o", aiff, text], check=True)
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True
        )
        with wave.open(wav) as w:
            raw = w.readframes(w.getnframes())
        import array

        a = array.array("h")
        a.frombytes(raw)
        peak, win = max(abs(x) for x in a), 160
        loud = [
            k
            for k in range(0, len(a) - win, win)
            if max(abs(x) for x in a[k : k + win]) > peak * 0.02
        ]
        speech = a[loud[0] : loud[-1] + win]
        pad = (-len(speech)) % BLOCK  # whole 20 ms blocks
        pcm = bytes(LEAD_MS * 16 * 2) + speech.tobytes() + bytes(pad * 2)
        speech_blocks = len(pcm) // 2 // BLOCK
        pcm += bytes(
            TAIL_MS * 16 * 2
        )  # 250 ms of digital silence (12.5 blocks: the last block is a half one)
        out.append({"text": text, "pcm": pcm, "speech_blocks": speech_blocks})
    return out


# ---------- the cross-process lock and the load average ----------
def load1():
    return float(
        subprocess.run(
            ["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True
        ).stdout.split()[1]
    )


def with_lock(fn):
    """Take /tmp/cadence-bench.lock, wait for load <= 6 (10 x 30 s), run fn(load_before), ALWAYS remove the lock."""
    deadline = time.time() + 30 * 60
    while True:
        try:
            os.mkdir(LOCK)
            break
        except FileExistsError:
            if time.time() > deadline:
                raise SystemExit("failed: lock not released in 30 min")
            time.sleep(5)
    try:
        before = load1()
        for _ in range(10):
            if before <= 6:
                break
            time.sleep(30)
            before = load1()
        res = fn()
        res["load1_before"], res["load1_after"] = before, load1()
        return res
    finally:
        with contextlib.suppress(OSError):
            os.rmdir(LOCK)


# ---------- Apple helper ----------
class Helper:
    def __init__(self, cmd):
        self.events, self.lock, self.tag, self.stderr = [], threading.Lock(), 0, []
        self.t_spawn = time.perf_counter()
        self.p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        self.peak_kb, self.alive = 0, True
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(
            target=lambda: [self.stderr.append(l) for l in self.p.stderr], daemon=True
        ).start()
        threading.Thread(target=self._rss, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            t = time.perf_counter()
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            ev["t"], ev["utt"] = t, self.tag
            with self.lock:
                self.events.append(ev)

    def _rss(self):
        while self.alive:
            r = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(self.p.pid)], capture_output=True, text=True
            ).stdout.strip()
            if r.isdigit():
                self.peak_kb = max(self.peak_kb, int(r))
            time.sleep(0.2)

    def wait_ready(self, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                for ev in self.events:
                    if ev["type"] == "ready":
                        return (ev["t"] - self.t_spawn) * 1000
            if self.p.poll() is not None:
                raise SystemExit(
                    f"failed: helper exited {self.p.returncode}: {b''.join(self.stderr)[-300:]!r}"
                )
            time.sleep(0.02)
        raise SystemExit("failed: helper never said ready")

    def close(self):
        self.alive = False
        with contextlib.suppress(OSError):
            self.p.stdin.close()
        end, maxrss = time.time() + 5, 0
        while True:
            pid, _, ru = os.wait4(self.p.pid, os.WNOHANG)
            if pid:
                maxrss = ru.ru_maxrss
                break
            if time.time() > end:
                self.p.kill()
                end = time.time() + 5
            time.sleep(0.05)
        self.p.returncode = 0
        return maxrss / 1024 / 1024  # macOS: bytes -> MB


def feed_blocks(h, pcm, t_clock):
    """Write pcm in 20 ms blocks at the clock; t_clock = [start, blocks so far]. Returns the write time of each block."""
    times = []
    for off in range(0, len(pcm), BLOCK * 2):
        target = t_clock[0] + t_clock[1] * 0.02
        while (left := target - time.perf_counter()) > 0:
            time.sleep(left - 0.0005 if left > 0.001 else 0)
        h.p.stdin.write(pcm[off : off + BLOCK * 2])
        times.append(time.perf_counter())
        t_clock[1] += 1
    return times


def run_apple(args, utts):
    binary = os.path.join(HERE, "cadence_stt")
    cmd = [binary, "tr-TR", "--mode", args.mode, "--silence-ms", str(args.silence_ms)] + (
        ["--frequent"] if args.frequent else []
    )
    h = Helper(cmd)
    load_ms = h.wait_ready()
    clock = [time.perf_counter() + 0.1, 0]
    plan = [(-1, utts[0])] + [
        (r, u) for r in range(args.repeats) for u in utts
    ]  # first = unmeasured warm-up
    records = []
    for n, (rep, u) in enumerate(plan):
        h.tag = n
        ref = normalize(u["text"])
        times = feed_blocks(h, u["pcm"], clock)
        t_last = times[u["speech_blocks"] - 1]
        # The stream is continuous like a live microphone: silence keeps flowing after the 250 ms tail, because the
        # Dictation model only emits its final while audio keeps arriving (cut the stream and the final comes with the
        # next utterance's audio). Feed until a final has come after the last speech sample and the finals hold >= 80 %
        # of the words (at most 3 s), 300 ms more, then stop (digital silence fed for > 1 s makes it hallucinate 'Evet').
        t_stop = None
        while True:
            now = time.perf_counter()
            with h.lock:
                fin = [
                    e
                    for e in h.events
                    if e["utt"] == n and e["type"] == "final" and e["text"].strip()
                ]
            words = sum(len(normalize(e["text"])) for e in fin)
            if t_stop is None and (
                (any(e["t"] >= t_last for e in fin) and words >= 0.8 * len(ref))
                or now - t_last > 3.0
            ):
                t_stop = now + 0.3
            if t_stop and now >= t_stop:
                break
            feed_blocks(h, bytes(BLOCK * 2), clock)
        time.sleep(0.4)
        clock[0], clock[1] = time.perf_counter(), 0  # the next utterance starts on a fresh clock
        if rep < 0:
            continue
        with h.lock:
            ev = [e for e in h.events if e["utt"] == n and e["type"] in ("volatile", "final")]
        finals = [e for e in ev if e["type"] == "final" and e["text"].strip()]
        final_text = " ".join(e["text"].strip() for e in finals)
        final_ms = (finals[-1]["t"] - t_last) * 1000 if finals else None
        first_ms, done = None, ""
        for e in ev:
            if e["type"] == "final":
                done = (done + " " + e["text"]).strip()
            elif finals and normalize(done + " " + e["text"]) == normalize(final_text):
                first_ms = (e["t"] - t_last) * 1000
                break
        hyp = normalize(final_text)
        records.append(
            {
                "text": u["text"],
                "final_text": final_text,
                "final_ms": final_ms,
                "first_complete_ms": first_ms,
                "edits": edits(ref, hyp),
                "ref_words": len(ref),
                "n_volatile": sum(e["type"] == "volatile" for e in ev),
                "n_final": len(finals),
            }
        )
    rss = h.close()
    return {
        "candidate": f"apple-dictation mode={args.mode}{' frequent' if args.frequent else ''}",
        "load_ms": load_ms,
        "peak_rss_mb": rss,
        "ps_peak_rss_mb": h.peak_kb / 1024,
        "records": records,
    }


# ---------- mlx-whisper ----------
def run_whisper(args, utts):
    import resource

    import mlx.core as mx
    import mlx_whisper
    import numpy as np
    from huggingface_hub import snapshot_download
    from mlx_whisper.transcribe import ModelHolder

    repo = "mlx-community/whisper-large-v3-turbo"
    t = time.perf_counter()
    path = snapshot_download(repo)
    download_s = time.perf_counter() - t

    def timed():
        t = time.perf_counter()
        ModelHolder.get_model(path, mx.float16)
        return (time.perf_counter() - t) * 1000

    def run(u):
        audio = np.frombuffer(u["pcm"], dtype=np.int16).astype(np.float32) / 32768.0
        t = time.perf_counter()
        r = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=path,
            language="tr",
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=None,
        )
        return (time.perf_counter() - t) * 1000, r["text"].strip()

    load_ms = timed()
    for _ in range(2):  # warm-up calls (the first compiles kernels), not counted
        run(utts[0])
    records = []
    for _rep in range(args.repeats):
        for u in utts:
            ms, text = run(u)
            ref = normalize(u["text"])
            records.append(
                {
                    "text": u["text"],
                    "final_text": text,
                    "final_ms": ms,
                    "first_complete_ms": None,
                    "edits": edits(ref, normalize(text)),
                    "ref_words": len(ref),
                    "n_volatile": 0,
                    "n_final": 1,
                }
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    return {
        "candidate": "mlx-whisper large-v3-turbo",
        "load_ms": load_ms,
        "peak_rss_mb": rss,
        "download_s": download_s,
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", choices=["apple", "whisper"])
    ap.add_argument("--mode", default="natural")
    ap.add_argument("--frequent", action="store_true")
    ap.add_argument("--silence-ms", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=len(SENTENCES))
    ap.add_argument(
        "--out",
        default=None,
        help="JSON result file (default: results_<candidate>_<mode>.json here)",
    )
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        utts = synth(tmp, args.limit)
    res = with_lock(lambda: (run_apple if args.candidate == "apple" else run_whisper)(args, utts))
    rec = res["records"]
    ok = [r for r in rec if r["final_ms"] is not None]
    summary = {
        "candidate": res["candidate"],
        "utterances": len(rec),
        "sentences": len(utts),
        "repeats": args.repeats,
        "wer_pct": round(100 * sum(r["edits"] for r in rec) / sum(r["ref_words"] for r in rec), 1),
        "final_ms": stats([r["final_ms"] for r in ok]),
        "missing_final": len(rec) - len(ok),
        "first_complete_ms": stats(
            [r["first_complete_ms"] for r in rec if r["first_complete_ms"] is not None]
        ),
        "peak_rss_mb": round(res["peak_rss_mb"], 1),
        "load_ms": round(res["load_ms"]),
        "load1_before": res["load1_before"],
        "load1_after": res["load1_after"],
    }
    for k in ("ps_peak_rss_mb", "download_s"):
        if k in res:
            summary[k] = round(res[k], 1)
    out = args.out or os.path.join(
        HERE,
        f"results_{args.candidate}_{args.mode if args.candidate == 'apple' else 'turbo'}{'_frequent' if args.frequent else ''}.json",
    )
    json.dump({"summary": summary, "records": rec}, open(out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, default=lambda x: round(x, 1)))
    for r in rec[: len(utts)]:
        print(
            f"  {r['final_ms'] and round(r['final_ms'])!s:>5} {r['first_complete_ms'] and round(r['first_complete_ms'])!s:>5} | {r['final_text'][:70]}"
        )


if __name__ == "__main__":
    main()
