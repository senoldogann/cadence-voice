# Local Turkish TTS on Apple M4 (measured 2026-12-02)

Machine: Apple M4, 10 cores, ~17 GB, macOS 26.6. Goal: first audio within ~150-250 ms of the text being known, natural voice.
**Naturalness was not judged: no one listened. The author must listen to the WAVs below.** The ASR round-trip WER only catches garbage / wrong words, it says nothing about how natural a voice sounds.

## Table

| Candidate | Turkish | First audio ms, warm, median of 3 (short / long) | RTF (median of 5 sentences) | Cold load | Peak RSS MB | Streams | ASR-roundtrip WER (38 words) | Licence / commercial use | How to run |
|---|---|---|---|---|---|---|---|---|---|
| **Apple Yelda** (`com.apple.voice.compact.tr-TR.Yelda`, quality "default") | yes | **14 / 19** (cold, first render in a fresh process: 429-437 ms) | 0.012 | 0.43 s (first render) | 43 | yes: `AVSpeechSynthesizer.write` hands out PCM buffers, time = first non-empty buffer | 0.0 | Apple system voice; terms for use in a shipped product **not verified** | `swiftc -O local/tts/apple_tts.swift -o /tmp/apple_tts; /tmp/apple_tts say - out.wav "metin" 4` |
| **Chatterbox Multilingual v3** (`mlx-community/chatterbox-multilingual-v3`, mlx-audio 0.6.9, fp16, Apple GPU) | yes (`lang_code="tr"`) | **7331 / 12086** | 2.75 (slower than real time) | 44.7 s (includes a 20 s one-off download of `mlx-community/S3TokenizerV2`) | 919 | no (the mlx-audio code says "Chatterbox doesn't support streaming"); whole-sentence time | 0.026 (1 word of 38) | MIT (HF metadata `mit`) = commercial yes | `local/tts/bench_chatterbox_mlx.py`; needs a reference clip (repo has no `conds.safetensors`) |
| **Piper tr_TR dfki medium** (`piper-tts`, ONNX, CPU) | yes (1 speaker, 22.05 kHz) | **103 / 256** (first sentence chunk) | 0.063 | 0.61 s | 264 | per sentence chunk (`PiperVoice.synthesize` yields chunks) | 0.079 (3 words) | voice data **CC BY-NC-SA 4.0** (MODEL_CARD read: dataset dfki-ot-data) = **commercial no**; engine GPL-3.0 (per research file, not re-read) | `python -m piper.download_voices tr_TR-dfki-medium`; `local/tts/bench_piper.py` |
| **Meta MMS-TTS Turkish** (`facebook/mms-tts-tur`, VITS, transformers, CPU) | yes | **816 / 1506** | 0.244 | 3.3 s | 738 | no | 0.105 (4 words) | CC-BY-NC-4.0 (HF metadata) = **commercial no** | `local/tts/bench_mms.py` (not tried on MPS) |
| **Coqui XTTS-v2** (`coqui-tts` 0.28, `coqui/XTTS-v2`) | yes (`tr`) | **failed**: no number | - | - | - | yes in principle (`inference_stream`), not measured | not measured | **CPML 1.0.0: "allows only non-commercial use of a machine learning model and its outputs" = commercial no** (text read at https://huggingface.co/coqui/XTTS-v2/raw/main/LICENSE.txt; `coqui.ai/cpml` and `coqui.ai/cpml.txt` answer 404 "Site not found") | `local/tts/bench_xtts.py` (does not run, see below) |

`Kokoro`, `Kyutai`, `Qwen3-TTS`, `Magpie` have no Turkish and were not tested. The "one extra candidate" is MMS-TTS: the quick HF search `turkish tts mlx` returned nothing, `turkish tts` by downloads returned only fine-tunes of other models (Orpheus, SpeechT5, Piper re-uploads) and `facebook/mms-tts-tur` was the one established model.

### XTTS-v2: failed (two tries)
1. coqui-tts 0.28.0 + transformers 5.25.0 + torch 2.15 (CPU): the model loads, then inference dies with `AttributeError: 'NoneType' object has no attribute 'get_seq_length'` (GPT-2 `past_key_values` is None). Loading also needs a writable copy of the checkpoint (`load_checkpoint` rewrites `model.pth`; the HF cache is read-only), so the harness takes `XTTS_DIR`.
2. Same with `transformers==4.57.6`: `ModuleNotFoundError: Could not import module 'GenerationMixin'` when importing `TTS.tts.layers.xtts.gpt` (cause not diagnosed). Install itself took about 1 minute (torch, torchaudio, torchcodec, six had to be added by hand: coqui-tts does not pull torch).
Licence makes it moot for a commercial product, so I stopped.

## Apple voices installed here
- `say -v '?' | grep -i tr_TR`: `Yelda  tr_TR`. `AVSpeechSynthesisVoice.speechVoices()` (via `apple_tts list`): 1 Turkish voice, `com.apple.voice.compact.tr-TR.Yelda`, quality **default** (compact). **No enhanced or premium Turkish voice is installed.**
- Apple's installable-voice catalog cached on this Mac (`/System/Library/AssetsV2/com_apple_MobileAsset_VoiceServices_CombinedVocalizerVoices/*.xml`, 41 assets) holds one tr-TR asset: `Cem` (male, 125 MB download, legacy vocalizer type). Whether System Settings offers an *Enhanced/Premium* Turkish voice: **not verified** (no GUI clicked).
- How a voice is downloaded (web sources, not clicked): System Settings -> Accessibility -> Read & Speak (macOS 15 and older: Spoken Content) -> System voice, info button -> pick Turkish -> download icon next to the voice (https://rakazo.com/voice-providers/macos, https://help.scriptation.com/en/article/are-there-better-playback-voices-available-wbbvl2). After that it shows up in `apple_tts list` with quality enhanced/premium and can be passed to `apple_tts say <voice-id>`.
- Cold start matters: the first render in a process costs ~430 ms; keep one `AVSpeechSynthesizer` alive and pre-warm it. Warm first buffer is 14-20 ms.

## Conditions and sample size
- 5 Turkish sentences: shortest `Merhaba, nasılsın bugün?` (24 chars), longest `Bak, şöyle yapabiliriz: önce raporu bitiririz, sonra da toplantıya geçeriz.` (75 chars). One voice per candidate, one machine, one session.
- First audio: median of 3 warm repeats per sentence (short and long) after one cold call and one render of each sentence. Apple: 4 renders in one process, run 1 cold, runs 2-4 warm. Streaming APIs (Apple, Piper): time to the first chunk. Whole-sentence APIs (Chatterbox, MMS): total synthesis time.
- RTF = synthesis time / audio duration, median over the 5 sentences (Apple: median of 3 warm runs per sentence).
- Peak RSS: `ps -o rss=` sampled every 100 ms (Apple: `ru_maxrss`).
- `vm.loadavg` (1/5/15 min) before the timing runs: Apple `5.36 5.67 5.58`, Chatterbox `5.15 5.61 5.56` (after: `6.21 5.83 5.65`), Piper `5.49 5.66 5.59`, MMS `4.97 4.94 5.25`. The Mac was never idle (baseline load ~5 from other work), so all absolute times are pessimistic. The load gate (wait while 1-min load > 6, 10 tries, 30 s apart) passed for all four timing runs. The cross-process lock `/tmp/cadence-bench.lock` was taken around every timing run and released afterwards (`local/tts/run_locked.sh`); the other helper's STT suite held it for 20+ minutes at a time. The ASR scoring and the failed XTTS tries ran later, when the load average had gone above 100 (not caused by these runs); that does not change WER, and no XTTS timing exists.
- ASR round-trip: `mlx-community/whisper-large-v3-turbo`, `language="tr"`, normalisation: `I->ı`, `İ->i`, lowercase, apostrophes removed, punctuation stripped, digits `3`/`12` mapped to `üç`/`on iki`. Remaining errors: Chatterbox dropped `Hmm`; Piper `taklime` for `takvime` and `Hem eme` for `Hmm`; MMS `topantını`, `erinde`, `geçiriz` and a missing `Hmm`. 38 words in total, so one word is 2.6 points; the sample is too small for ranking close values.
- The Chatterbox voice is a **clone of the Apple Yelda render** (`ref_yelda.wav`, ~15 s, made by `apple_tts`), because the model repo ships no default voice. Its naturalness depends on that reference; a clean human reference clip of the target voice may sound different.

## What I could not verify
- Naturalness of every voice (no listening). Any MOS-like score.
- Apple enhanced/premium Turkish availability and quality; Apple's terms for shipping synthesized output in a product.
- XTTS-v2 speed and quality (does not run with current coqui-tts/transformers); XTTS on MPS.
- Piper GPL engine text (taken from the earlier research file); licences of the `fahrettin` and `fettah` Piper voices.
- Chatterbox with 4/8-bit quantisation or on PyTorch MPS (`chatterbox-tts`): not tried. The fp16 MLX run is 30-80x over the latency budget, so a quantised variant would need a 10x gain to matter.
- MMS-TTS on MPS.

## Files
- Code: `local/tts/apple_tts.swift`, `bench_common.py`, `bench_apple.py`, `bench_chatterbox_mlx.py`, `bench_piper.py`, `bench_mms.py`, `bench_xtts.py`, `asr_wer.py`, `run_locked.sh`.
- Raw numbers: `/tmp/cadence-tts-venv/results/*.json` (throw-away, not in the repo); venvs under `/tmp/cadence-tts-venv/`.
- Samples (outside the repo), `NN.wav` for NN = 01..05 in the order of the sentences:
  - `~/workspace/cadence-samples/tts/apple/`
  - `~/workspace/cadence-samples/tts/chatterbox-mlx/`
  - `~/workspace/cadence-samples/tts/piper-dfki/`
  - `~/workspace/cadence-samples/tts/mms-tts-tur/`
  - XTTS-v2: no samples (failed).
- Reference clip for the Chatterbox clone: `/tmp/cadence-tts-venv/ref_yelda.wav` (throw-away).
