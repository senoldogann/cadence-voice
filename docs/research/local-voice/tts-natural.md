# Natural Turkish TTS: all candidates in one table (2026-12-03)

Apple M4, 17 GB. Details and quotes: `tts.md` (first round), `tts-natural-A.md` (Canora, Pocket, Supertonic), `tts-natural-B.md` (cloning and large models), `tts-cloud-reference.md` (cloud bar). Listening files: local listening files (not published) (`<voice>_ilk-ses-<ms>ms_<NN>.wav`, NN = sentence 1 to 5; ms = time to first sound for that sentence).

**Naturalness: the author judges it by ear; the column is empty on purpose.** No number here says how human a voice sounds. ASR round trip only catches wrong words.
**Load caveat:** the machine was busy during every measurement (load average 4 to 140). Times are upper bounds; the order of the voices is what counts.

| Voice | Naturalness (author) | Turkish | First sound ms (short / long) | Streams | RSS MB | Licence (commercial use) | Notes |
|---|---|---|---|---|---|---|---|
| Apple Yelda compact (first round) | "too artificial" (author) | yes | 14 / 19 | yes | 43 | Apple system voice, terms for shipping not verified | the speed floor |
| Apple Yelda enhanced | | yes | 15 to 28 | yes | n/m | same | file `apple-yelda-enhanced_*` |
| Apple Cem enhanced / compact | | yes | 25 to 34 / 18 to 30 | yes | n/m | same | file `apple-cem-*` |
| **Pocket-TTS Turkish** female_1 / female_2 / male_1 | | yes, WER 1.9 % on its card | 112 / 83, 150 / 127, 75 / 69 | **yes (~80 ms pieces)** | 1050 to 1200 | **CC-BY-4.0 weights + Apache-2.0 code: yes, with attribution** | trained on synthetic speech of another TTS, so its ceiling is that teacher voice (inference); neutral, emotion tags not tried |
| **Canora** elif / emre | | yes, card UTMOS 4.24 / 4.04 (automatic score) | 1140 / 2684, 716 / 1930 | no (whole sentence) | 1220 to 1250 | **Apache-2.0: yes** | needs `espeak-ng` (GPL-3.0 program, matters only if shipped); best card score of the free ones |
| Supertonic 3 F1 / M1 | | `tr` listed | 1381 / 3914, 1193 / 3313 | no | 530 | MIT code, OpenRAIL-M weights: yes, with restrictions (machine-generated disclaimer, no impersonation) | smallest memory |
| Chatterbox Multilingual v3, human FLEURS reference | | yes | 18 600 to 69 000 under load 37 to 65 (first round on a quieter machine: 7331 / 12086) | no | ~920 | MIT: yes | cloning; real-time impossible; files `chatterbox-v3-fleurs-f_*` |
| Chatterbox 8-bit, same reference | | yes | 7100 to 20 100 under load | no | n/m | MIT: yes | files `chatterbox-8bit-fleurs-f_*`; 4-bit not generated |
| VoxCPM2 (2B, 48 kHz) | | "Turkish" in the 30-language list of the original card; the mlx build lists only en, zh, id, ja, ko | **not measured** (skipped on the author's order: the Mac was overloaded and no new voice is tried before the author picks; the 5 GB download was deleted again) | streaming exists in the PyTorch package, CUDA-targeted | n/m | Apache-2.0: yes | the one heavy candidate worth trying when the machine is quiet: `KIND=voxcpm2 NAME=voxcpm2-fleurs-f MODEL=mlx-community/VoxCPM2-bf16 REF=cadence-samples/ref/ref_fleurs_f.wav` through `bench_natural_B.py` |
| Fish Audio S2 Pro (5B) | | yes | not measured | yes | n/m | **research only, commercial needs a licence** | out |
| OmniVoice (0.6B) | | 600 languages | not measured | n/m | n/m | **weights CC-BY-NC** | out |
| F5-TTS Turkish (Anka-TTS 336M) | | yes, WER 1.73 % | not measured | no | n/m | **weights CC-BY-NC** (other fine-tunes: no licence on the card) | out |
| Orpheus Turkish fine-tunes (3B) | | yes | not measured | n/m | n/m | not read | own card WER 0.72, RTF 2.2: too poor and slow |
| CosyVoice 2/3, Qwen3-TTS, Kyutai TTS | | **no Turkish** | - | - | - | - | out |
| Cartesia sonic-3.6, Inworld, xAI (cloud bar) | | yes | 124 / 197 / 259 median | yes | - | paid | what "good" sounds like; never the default |

n/m = not measured. Cloud numbers from `tts-cloud-reference.md`.

## Reading the table (inference, not a listening result)
1. Only **Pocket-TTS Turkish** is free for commercial use, streams and is already under 300 ms with no tricks (70 to 220 ms). It is the default candidate for the loop; if the author finds it too artificial the others are all slower.
2. **Canora** has the best published quality score of the free ones but returns a whole sentence in 0.7 to 3.4 s. It becomes usable only with sentence splitting (below).
3. Cloning models (Chatterbox, VoxCPM2) will sound closest to a real person if the reference is a real, relaxed recording, but today they are far from real time on this Mac. They are for the later "Dot's own voice" step (7f), not for the loop.

## Path to first sound under 300 ms with a natural voice
1. **Opener at 0 ms:** play a pre-rendered short clip (hı hı, hmm, evet, bir saniye) as soon as the user stops. Clips come from the author's own recording (`reference-reading.md`, optional part), because none of Canora or Pocket pronounces "hmm" as a hum (it came back as "Hemen"). Cadence already has the filler trigger; only the audio source changes.
2. **Sentence streaming from the LLM:** cut the model's text at the first comma or full stop (or after about 6 words) and send each piece to the TTS at once. Pocket needs only the first piece (under 150 ms). For Canora the first piece is 3 to 5 words, which is about 0.5 to 0.8 s: expected, not measured. The opener covers that gap, so the author hears sound at about 0 ms and the real voice at under 1 s.
3. **Keep the model warm:** one resident process, one warm-up synthesis at start (a cold first render costs about 430 ms on Apple, more on the others).
4. **Overlap:** synthesize piece N+1 while piece N plays; with RTF 0.27 to 0.55 (Pocket) it stays ahead.
5. Measure the whole chain with the real microphone before calling it done: not done yet.

## Not done, and why
- VoxCPM2, Fish, OmniVoice, 4-bit Chatterbox: not timed or sampled, and their downloads (28 GB) were deleted from the Hugging Face cache. The author asked to keep the Mac light and the load average was 75 to 170 after a restart; these models are 2 to 5 billion parameters. Fish and OmniVoice are non-commercial anyway.
- Kept in the cache (7.6 GB): Canora, Pocket, Chatterbox v3 and 8-bit, whisper-large-v3-turbo (for the WER check).
- No naturalness judgement by me. The author listens to the 99 files and picks.
- Re-measuring on a quiet machine: `local/tts/run_locked.sh` waits for a quiet load, then runs.
