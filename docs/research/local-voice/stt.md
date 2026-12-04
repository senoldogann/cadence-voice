# Local streaming speech-to-text for Turkish on this Mac (Apple M4, 10 cores, ~17 GB, macOS 26.6)

Question: which local engine gives Turkish text fast enough for a 300 ms first-sound budget after the user stops speaking.
Measured with `local/stt/bench_stt.py` (harness) and `local/stt/cadence_stt.swift` (Apple helper). Not committed.

## Result

Latencies are in ms from the LAST SPEECH SAMPLE fed (the endpoint), which already includes the 250 ms of silence the caller
feeds (audio time, not compute): an Apple final at ~200 ms means the model needed ~200 ms of silence, no extra compute.
For mlx-whisper the endpoint-to-final figure is 250 ms (silence hangover of a VAD chunker) + the transcribe call.

| Candidate | Turkish WER | endpoint-to-final p50 / p95 | endpoint-to-first-complete-partial p50 / p95 | peak RSS MB | load time | streaming | licence | how run |
|---|---|---|---|---|---|---|---|---|
| Apple DictationTranscriber, `--mode natural --frequent` (model's own endpointing) | 5.8 % | 2097 / 2478 (worst 2775; 0 of 36 without final) | 355 / 516 (n=35) | 101 (helper process only; the model runs in system speech services, not counted) | 0.3 s | yes (volatile + final) | OS-bundled (Apple macOS licence) | `cadence_stt tr-TR --mode natural --frequent` |
| Apple DictationTranscriber, `--mode cycle` (energy gate 200 ms, fresh prepared analyzer per utterance) | 5.2 % | 218 / 247 (worst 263; 0 of 36 without final) | 205 / 234 (n=26) | 90 (helper process only; the model runs in system speech services, not counted) | 0.3 s | yes (volatile + final) | OS-bundled (Apple macOS licence) | `cadence_stt tr-TR --mode cycle` |
| Apple DictationTranscriber, `--mode finalize` (energy gate 200 ms, `finalize(through:)`) | 5.5 % | 249 / 438 (worst 1847; 0 of 36 without final) | 190 / 265 (n=33) | 45 (helper process only; the model runs in system speech services, not counted) | 2.4 s | yes (volatile + final) | OS-bundled (Apple macOS licence) | `cadence_stt tr-TR --mode finalize` |
| Apple DictationTranscriber, plain `--mode natural` (no frequent finalization) | 100.0 % | – / – (worst –; 3 of 3 without final) | n/a | 18 (helper process only; the model runs in system speech services, not counted) | 0.8 s | volatile only | OS-bundled (Apple macOS licence) | `cadence_stt tr-TR --mode natural` |
| mlx-whisper 0.4.3, `mlx-community/whisper-large-v3-turbo` (fp16) | 5.5 % | 3096 / 3951 (worst 4265; 0 of 36 without final) | n/a | 660 | 1.3 s | no (utterance at once; partials n/a) | whisper MIT, mlx-whisper MIT | `uv run --with mlx-whisper python bench_stt.py whisper` |

First complete partial = first volatile whose text (after the finals already emitted for the utterance) equals the final
text of that utterance. WER = corpus-level word error rate against the sentence (Turkish lower-casing I->ı İ->i,
punctuation stripped, digits spelled out in Turkish on both sides), over all measured utterances.

Transcripts of the first repeat (reference | Apple | mlx-whisper):

| reference | results_apple_natural_frequent.json | whisper |
|---|---|---|
| Merhaba, bugün hava çok güzel. | bugün hava çok güzel | Merhaba, bugün hava çok güzel. |
| Yarın saat kaçta toplantım var? | yarın saat kaçta toplantım var | Yarım saat kaçta toplantım var? |
| Lütfen bana en yakın eczanenin nerede olduğunu söyler misin? | lütfen bana en yakın eczanenin nerede olduğunu söyler misin | Lütfen bana en yakın eczanenin nerede olduğunu söyler misin? |
| Şu anda ofisteyim ve öğleden sonra üç buçukta seninle konuşabilirim. | şu anda ofisteyim ve öğleden sonra 3:30'da seninle konuşabilirim | Şu anda ofisteyim ve öğleden sonra 3.30'da seninle konuşabilirim. |
| Toplantıyı 15 Aralık 2026 tarihine ertelemek istiyorum. | toplantıyı 15 Aralık 2026 tarihine ertelemek istiyorum | Toplantıyı 15 Aralık 2026 tarihine ertelemek istiyorum. |
| Sepetimde 12 ürün var ve toplam tutar 349 lira. | sepetimde 12 ürün var ve toplam tutar 349 TL | Tepetimde 12 ürün var ve toplam tutar 349 lira. |
| Çocuklar için şöyle bir çorba ve ızgara köfte yaptık, üstüne de tatlı olarak sütlaç yedik. | çocuklar için şöyle bir çorbam ızgara köfte yaptık üstüne de tatlılı olarak sütlaç yedik | Çocuklar için şöyle bir çorba ve ızgara köfte yaptık, üstüne de tatlı olarak sütlaç yedik. |
| İstanbul'dan Ankara'ya giden son tren ne zaman kalkıyor? | İstanbul'dan Ankara'ya giden son tren ne zaman kalkıyor | İstanbul'dan Ankara'ya giden son tren ne zaman kalkıyor? |
| Çığlık atan öğrenciler şaşkınlıkla güneşe baktı. | Çığlık atan öğrenciler şaşkınlıkla güneşe baktı | Çılık atan öğrenciler şaşkınlıkla güneşe baktı. |
| Telefonumun şarjı bitmek üzere, lütfen beni yarın sabah yedide uyandır. | telefonumun şarjı bitmek üzere lütfen beni yarın sabah yedide uyandır | Telefonumun şarjı bitmek üzere, lütfen beni yarın sabah 7'de uyandır. |
| Bugün hangi filmleri izleyebiliriz? | bugün hangi filmleri izleyebiliriz | Bugün hangi filmleri izleyebiliriz? |
| Annem akşam yemeği için Kayseri'den gelen mantıyı pişirdi ve hepimiz çok mutlu olduk. | akşam yemeği için Kayseri'den gelen mantıyı pişirdi ve hepimiz çok mutlu olduk | Anlam akşam yemeği için Kayseri'den gelen mantıyı pişirdi ve hepimiz çok mutlu olduk. |

## Load average and sample size

- Apple DictationTranscriber natural: vm.loadavg 1-min before 5.95, after 3.84; 36 utterances = 12 sentences x 3 repeats
- Apple DictationTranscriber cycle: vm.loadavg 1-min before 5.24, after 4.83; 36 utterances = 12 sentences x 3 repeats
- Apple DictationTranscriber finalize: vm.loadavg 1-min before 5.55, after 39.87; 36 utterances = 12 sentences x 3 repeats
- Apple DictationTranscriber natural: vm.loadavg 1-min before 113.32, after 114.75; 3 utterances = 3 sentences x 1 repeats
- whisper: vm.loadavg 1-min before 10.43, after 31.82; 36 utterances = 12 sentences x 3 repeats

First pass of the same runs, made earlier under an even heavier load (1-min load 18 to 233; kept as `local/stt/*.run1.json`):
- results_apple_natural_frequent.json: final p50 / p95 2111 / 2613 ms, WER 5.2 %, load1 72.48 -> 31.48
- results_apple_cycle.json: final p50 / p95 232 / 354 ms, WER 6.1 %, load1 233.1 -> 94.95
- results_apple_finalize.json: final p50 / p95 251 / 310 ms, WER 5.2 %, load1 18.61 -> 22.53
- results_whisper_turbo.json: final p50 / p95 2174 / 2307 ms, WER 5.5 %, load1 114.88 -> 121.96

Each candidate except plain natural (3 sentences x 1 repeat, evidence only): 12 Turkish sentences (4 to 20 words: questions, numbers, a date, `ş ğ ı ö ü ç`) x 3 repeats, one
unmeasured warm-up utterance first. The 1-minute load average was ABOVE the 6 gate during parts of this session (system
daemons and other runs on the Mac; the gate waits 10 x 30 s and then runs anyway), so absolute times may be inflated:
see the load figures above per run. Cross-process lock `/tmp/cadence-bench.lock` was held for every timed section.

## Behaviour of the Apple helper (observed with a 2-sentence debug probe, one run each, not in the JSON)

- Plain `DictationTranscriber` with `volatileResults`: only volatile results ever arrive while the stream stays open
  (2 s of continued silence checked); the text accumulates across utterances in one volatile string. No EOF-free final.
- `frequentFinalization`, the helper's `finalize(through:)` after 200 ms of quiet, or a fresh analyzer per utterance
  (`cycle`): a final arrived 194 to 231 ms after the last speech sample (natural+frequent 205, finalize 231, cycle 197 ms in this 2-sentence probe, but the 36-utterance bench gives natural+frequent a final p50 of ~2.1 s: the model's own endpointing is NOT reliably ~200 ms, only the helper-driven `finalize`/`cycle` are;
  the last volatile was complete 86 to 190 ms after the last sample). No stall on `finalize(through:)` at the end of the open
  sequence in this probe, contrary to the note in the Dot probe.
- Finals need audio to keep arriving: with the stream cut after the 250 ms tail the final did not come within 3 s and
  surfaced only with the next utterance's audio (first bench run, 42 of 45 utterances without a timely final). Feed
  silence continuously (like a live mic) until the final arrives.
- Digital silence fed for ~1 s makes the model hallucinate a volatile `Evet`; a real microphone's noise floor will
  behave differently. A comma pause inside a sentence (the TTS pauses ~0.5 s at "Merhaba,") yields a separate early final.

## Licences (each from a file or page actually opened)

- Apple frameworks (Speech / DictationTranscriber): OS-bundled; macOS licence text
  `/System/Library/CoreServices/Setup Assistant.app/Contents/Resources/en.lproj/OSXSoftwareLicense.rtf` opens with
  "SOFTWARE LICENSE AGREEMENT FOR macOS Tahoe 26". Proprietary, used via the OS, not redistributable; the Turkish model
  asset is downloaded by macOS (`AssetInventory`).
- Whisper large-v3-turbo: model card `https://huggingface.co/openai/whisper-large-v3-turbo` front matter `license: mit`;
  `https://raw.githubusercontent.com/openai/whisper/main/LICENSE` is "MIT License, Copyright (c) 2022 OpenAI". The MLX
  conversion `mlx-community/whisper-large-v3-turbo` has no licence field in its own card (only "converted to MLX format").
- mlx-whisper 0.4.3: installed wheel `mlx_whisper-0.4.3.dist-info/METADATA` says `License: MIT` (Author: MLX Contributors).
  Its LICENSE file was not shipped in the wheel and the raw-GitHub LICENSE URL I tried returned 404, so the file itself was
  not read.

## Could not verify

- Real microphone speech: `say` (Yelda, the only tr_TR voice on this Mac, so a single voice) is clean synthetic speech and
  says nothing about WER or endpointing on real recordings, noise or accents.
- Apple peak RSS excludes the system speech service that runs the model; no whole-system memory figure was taken.
- The energy gate of `finalize`/`cycle` is for digital silence; a real VAD is needed in front with a real mic.
- A stale `/tmp/cadence-bench.lock` (created by a benchmark process of this run that I killed) blocked both helpers for
  a while; I removed it after checking that nothing held it.
