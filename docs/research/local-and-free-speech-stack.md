# Local and free speech stack for cadence-voice (Turkish first)

> **Note from the maintainer:** written against the draft of the `local` profile that existed before commit 95919eb. Sections 0.3, 5 and 6 describe that draft (`local:kokoro`, `faster-whisper-small`, `ollama:qwen3:8b`). The profile in the commit follows this research: Piper `tr_TR-dfki-medium` for TTS (non-commercial voice), `Systran/faster-whisper-small` for STT so that it runs on any CPU, `ollama:gemma3:4b`. See docs/PROVIDERS.md for what was then checked.

Research notes, read and measured on **2026-12-02** (MacBook with Apple M4, 16 GB, macOS 26; Docker Desktop 29.7.2).
Scope: a fully local or free fallback path for the cloud keys cadence-voice uses today (Deepgram STT, Cartesia TTS, OpenAI/Anthropic LLM, LiveKit Cloud).

**Legend.** **V** = read in a primary source this session (URL in the row). **M** = I ran it on this Mac. **U** = unverified (what I looked at is stated). Nothing in this file is from memory.
**Caveat that applies to every "M" number:** the machine was shared with other jobs (load average 14-17 during the runs), so latencies are upper bounds, and my accuracy tests are 4 synthetic sentences, a smoke test, not a benchmark.

---

## 0. Answer in short

1. **Is it healthy to depend on this many keys?** Fine for a prototype, fragile for production. Every key is its own outage, billing, rate-limit and terms surface, and the free allowances are small: LiveKit Build is a *hard cap* of 1,000 agent minutes and 5 concurrent sessions (V); Cartesia's free plan is 20K credits at 1 credit per character, roughly **27 minutes of speech a month** (V); Deepgram's $200 credit is generous (about 43,000 Nova-3 minutes, no expiry, no card, V). TTS is the weakest link. The cheapest hedges: self-host the LiveKit server for dev and CI (Apache-2.0, verified running, section 4), and keep a *chain* with a local fallback (the repo's new `providers` layer already has this shape).
2. **Local Turkish STT is solved well enough; local Turkish TTS is not.** Whisper large-v3-turbo is, with large-v3 and the licence-capped mihu 66M model, the quality leader that runs locally (12.9% WER on a 7-source Turkish benchmark, section 1). For TTS I could not verify any local model that is *Turkish + good + commercially usable + streaming* at once (section 2). Production-grade Turkish TTS today means a cloud key (Google Chirp 3 HD, Cartesia Sonic) or an unofficial free endpoint.
3. **Two things to fix in the repo's `local` preset** (read only, not edited): `local:kokoro` cannot speak Turkish (Kokoro has no Turkish voices), and `faster-whisper-small` is the worst-fitting Whisper size for Turkish (21.7% WER vs 12.9% for large-v3-turbo). See section 6.
4. **NVIDIA's new Nemotron 3.5 ASR does support Turkish and streams** (Parakeet v3 / Canary v2 do not), runs on this M4's Metal GPU and exposes an OpenAI-compatible endpoint, but its Turkish accuracy on varied audio is poor (38% WER on the community board; 36% in my smoke test) and LiveKit's realtime path needs a shim (section 1, section 7). Not a default.

---

## 1. Speech-to-text (Turkish, local or self-hosted)

Turkish accuracy comes from the **TurkASR-Bench** community leaderboard (Nur Yagmur Tuncer, data file dated 2026-11-24): 743 utterances from each of 7 sources (Common Voice 17, FLEURS, Khan Academy, MediaSpeech, VoxForge, YouTube, Real-TurnTurk spontaneous dialogue), 5,200 scored, digits spelled out in Turkish, scored with `jiwer`. It is a single third-party maintainer, not a standards body: treat it as strong evidence, not as ground truth. All WER values are %, lower is better.

| Model (weights) | ALL (7 sets) | FLEURS-tr | CV17-tr | Spontaneous dialogue |
|---|---|---|---|---|
| whisper-large-v3 | **12.83** | 6.06 | 9.36 | 55.93 |
| whisper-large-v3-turbo | **12.92** | 6.44 | 10.57 | 56.57 |
| whisper-large-v2 | 15.32 | 6.25 | 12.18 | 63.99 |
| whisper-medium | 16.05 | 8.37 | 15.95 | 62.62 |
| whisper-small | 21.71 | 14.84 | 26.32 | 66.06 |
| nvidia/nemotron-3.5-asr-streaming-0.6b | 38.06 | 13.81 | 54.12 | 90.26 |
| mihuai/turkish-stt-66m-v2 (streaming, CPU) | 12.89 | 6.57 | 8.66 | 55.51 |
| oayk/zipformer-asr-turkish-v1 (streaming 640 ms) | 15.55 | 9.33 | 16.98 | 57.54 |

Source for the table: https://huggingface.co/spaces/y0mur/turkish-asr-leaderboard/resolve/main/turkasr_bench.json (redirects to the `yagmurtuncer/turkish-asr-leaderboard` Space; README "Last updated: November 2026"). **Read this line twice:** every model scores 55-90% on *spontaneous dialogue*. For a voice agent that is the realistic condition; plan for STT errors in the prompt design and test with real call audio.

### 1.1 Comparison table

| Option | Turkish support | Streaming | Latency | Licence | How to run | Source |
|---|---|---|---|---|---|---|
| **faster-whisper behind Speaches** (OpenAI-compatible server) | Yes, it is Whisper (rows above). Model ids exist on HF: `Systran/faster-whisper-large-v3`, `deepdml/faster-whisper-large-v3-turbo-ct2` (V) | `/v1/audio/transcriptions` with SSE streaming of segments, plus a Realtime WebSocket (`/v1/realtime`, transcription-only mode) (V). LiveKit-side compatibility **U** | Docs warn real-time needs CUDA; no M4 number (**U**). Docker on macOS offers only the CPU image | Speaches MIT; faster-whisper MIT (GitHub API, 2026-12-02). Speaches: 3,795 stars, last push 2026-11-30, latest *tagged* release v0.9.0-rc.3 (2025-12-27) | Linux GPU: `docker run --rm --detach --publish 8000:8000 --name speaches --volume hf-hub-cache:/home/ubuntu/.cache/huggingface/hub --gpus=all ghcr.io/speaches-ai/speaches:latest-cuda`. CPU: same without `--gpus`, image `:latest-cpu`. Then `uvx speaches-cli model download Systran/faster-whisper-large-v3` (command form from the docs, shown there with another model id) | https://speaches.ai/installation/ , https://speaches.ai/usage/speech-to-text/ , https://speaches.ai/usage/realtime-api/ , https://github.com/speaches-ai/speaches |
| **whisper.cpp server** | Yes (Whisper); same WER rows | No: the server takes WAV uploads and returns the result (V) | Metal on Apple silicon, optional Core ML encoder on the Neural Engine ("more than 3x faster than CPU-only") (V). No M4 number (**U**) | MIT; v1.9.6 (2026-11-23) | `whisper-server -m models/<ggml model>.bin -l tr --host 127.0.0.1 --port 8080 --inference-path /v1/audio/transcriptions` (flags `-l`, `--host`, `--port`, `--inference-path` read in the server README; **not run here**; default path is `/inference`, so OpenAI-SDK field compatibility is **U**) | https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/examples/server/README.md , https://github.com/ggml-org/whisper.cpp |
| **mlx-whisper / mlx-audio server** (Apple silicon only) | Yes (Whisper). **M:** `mlx-community/whisper-large-v3-turbo` on my 4 sentences: 15.9% WER (mostly numerals, "15.30" and "9'da", scored against spelled-out references, plus a city name (\"…'ya\") heard as a common word) | No (file in, text out) | **M:** 2.4-3.5 s per 5.5-6.5 s clip, warm, under heavy shared load (so an upper bound) | mlx-whisper MIT (PyPI 0.4.3, 2025-08-29); mlx-audio MIT | `pip install mlx-audio` then `mlx_audio.server --host 127.0.0.1 --port 8000`; request `POST /v1/audio/transcriptions` with `model=mlx-community/whisper-large-v3-turbo-asr-fp16` (all from the mlx-audio README; **server not run here**, only the `mlx_whisper` library) | https://raw.githubusercontent.com/Blaizzy/mlx-audio/main/README.md , https://raw.githubusercontent.com/ml-explore/mlx-examples/main/whisper/README.md |
| **NVIDIA Nemotron 3.5 ASR streaming 0.6B** via **NeMo-Speech.cpp** | **Yes, tr-TR is in the "transcription-ready" tier** (V). Card WER on FLEURS-tr 12.34 (80 ms chunks) down to 11.17 (1.12 s); community board 38.06 overall (table above); **M:** 36.4% on my 4 sentences, first words clipped and the question particle glued to the previous word ("uygunmu", "varmı") | **Yes**, cache-aware streaming, 80 ms to 1.12 s chunks; server has `/v1/audio/transcriptions/realtime` WebSocket and, "for backward compatibility", `/v1/realtime` (V) | **M:** Metal GPU on this M4, offline request median **0.39 s** for ~6 s of audio (loaded machine). NVIDIA publishes RTX 4090 and CPU numbers only | Runtime Apache-2.0; weights OpenMDW-1.1 ("ready for commercial use", model card) | **M (v0.3.0, checksum verified):** `curl -fsSL -O https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.3.0/nemo-speech-0.3.0-macos-aarch64-metal.tar.gz`, extract, `nemo-speech pull nemotron-3.5` (707 MiB), `nemo-speech serve --asr-model nemotron-3.5 --port 8080`. Linux archives exist for x86_64 `cpu`, `cuda`, `vulkan` | https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b , https://github.com/NVIDIA/NeMo-Speech.cpp , https://raw.githubusercontent.com/NVIDIA/NeMo-Speech.cpp/main/docs/api.md |
| **NVIDIA Parakeet-TDT-0.6B-v3** and **Canary-1B-v2** | **No.** Both support 25 European languages and Turkish is not among them (V). Do not use for Turkish | n/a | n/a | CC-BY-4.0 | n/a | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 , https://huggingface.co/nvidia/canary-1b-v2 |
| **mihuai/turkish-stt-66m-v2** | Turkish only; board 12.89 overall (on par with Whisper large-v3) | **Yes**, ~320 ms chunks, partial results (card) | Faster than real time on one CPU thread (card, in-house) | **mihu Community License, not open source:** free only while annual revenue stays below USD 500,000, attribution "Powered by mihu" required, a registration may be required, a separate commercial agreement at or above USD 500,000 (LICENSE text read) | `pip install turkish-stt` (2.0.0+), `mihu_stt.transcribe("audio.wav")` (card). No OpenAI-compatible server found (**U**) | https://huggingface.co/mihuai/turkish-stt-66m-v2 , https://huggingface.co/mihuai/turkish-stt-66m-v2/raw/main/LICENSE |
| **oayk/zipformer-asr-turkish-v1** | Turkish only; board 15.55 overall (640 ms streaming). Card claims 5.28% on FLEURS-tr with an LM (author's number) | **Yes**, 640 ms / 320 ms / full context | 19.9M parameters, CPU-oriented (card); no M4 number | **Apache-2.0** (weights and code) | `sherpa-onnx` model (tag on the card); no OpenAI-compatible server found (**U**) | https://huggingface.co/oayk/zipformer-asr-turkish-v1 |

**Why LiveKit's `openai.STT` matters here.** In `livekit-plugins-openai` 1.9.0 (I read the installed wheel) `STT(base_url=..., use_realtime=...)`: `use_realtime` defaults to **False** for any model that is not `gpt-realtime-whisper` / `gpt-live-transcribe`, which makes the STT *non-streaming* (`streaming=False`), so `AgentSession` chunks audio with the VAD you give it (Silero). With `use_realtime=True` it opens a WebSocket at `{base_url}/realtime?intent=transcription&model=<model>` and speaks the OpenAI realtime-transcription events. Details and the measured result against NeMo-Speech.cpp are in section 7.

---

## 2. Text-to-speech (Turkish, local, self-hosted or free no-key)

I found **no published Turkish-specific quality score (MOS or WER round-trip) for any of these**; "voice quality" below is therefore only what the sources claim, and the author must listen. Streaming and time-to-first-audio are **U** unless marked M.

| Option | Turkish support | Streaming / time to first audio | Voice quality | Licence (commercial use?) | How to run (M4 / Linux) | Source |
|---|---|---|---|---|---|---|
| **Chatterbox Multilingual V3** (Resemble AI, 0.5B) | **Yes**: "Arabic, Danish, ... Turkish, Chinese" among 23 languages (V) | Not stated for Turkish. The low-latency "Turbo" (350M) and "Nano" (110M) variants are described for English voice agents; **U** for Turkish | Card claims better speaker similarity and fewer hallucinations than V2; no Turkish evaluation (**U**) | **MIT**. The GitHub README says the code "stays public as an archive ... with no support, updates, or paid tier" (V) | M4: `mlx-community/chatterbox-multilingual-v3` through mlx-audio (README table lists "Chatterbox v2/v3, 23 languages"; **not run here**). Linux: PyTorch; GPU strongly implied, **U** | https://huggingface.co/ResembleAI/chatterbox , https://raw.githubusercontent.com/resemble-ai/chatterbox/master/README.md , https://raw.githubusercontent.com/Blaizzy/mlx-audio/main/README.md |
| **Piper `tr_TR`** (Speaches serves `speaches-ai/piper-tr_TR-{dfki,fahrettin,fettah}-medium`) | Yes, 3 single-speaker "medium" voices (names from the HF API). `rhasspy/piper-voices` today lists only `dfki` (63 MB, 22,050 Hz, finetuned from an English voice) | CPU, fast; **U** for exact TTFB | Not stated | Engine **GPL-3.0** (`OHF-Voice/piper1-gpl`; its README asks for maintainers). **dfki voice data is CC BY-NC-SA 4.0 = non-commercial** (MODEL_CARD). Licences of fahrettin / fettah: **not read** | `pip install piper-tts`, or serve through Speaches `latest-cpu`; works on M4 and Linux | https://huggingface.co/rhasspy/piper-voices/raw/main/tr/tr_TR/dfki/medium/MODEL_CARD , https://github.com/OHF-Voice/piper1-gpl , https://huggingface.co/api/models?author=speaches-ai&search=tr_TR |
| **Coqui XTTS-v2** (maintained fork `idiap/coqui-ai-TTS`, MPL-2.0 code) | Yes, `tr` in the 17-language list, Turkish example in the card (V) | Card gives no latency figure (**U**) | Card advertises voice cloning from a short clip | Weights under the **Coqui Public Model License**: I could not read the text (coqui.ai/cpml answers 404), so commercial use is **U**; a third-party guide calls it non-commercial by default (snippet only, page not opened) | `pip install coqui-tts`; GPU recommended (**U**) | https://huggingface.co/coqui/XTTS-v2 , https://github.com/idiap/coqui-ai-TTS |
| **edge-tts** (Microsoft Edge "read aloud" service, no key) | Yes: `tr-TR-EmelNeural` (female) and `tr-TR-AhmetNeural` (male), listed by `edge-tts --list-voices` (**M**) | Yes, audio chunks over WebSocket. **M:** first audio chunk median **0.89 s** (0.78-1.16 s over 6 runs, each with a fresh connection, from Northern Europe on this M4), 1.25 s for the whole 67-character sentence | Neural voices, "Friendly, Positive" tags (**M**); subjective quality **U** | Library **LGPL-3.0** (MIT for one file); latest 7.4.2 (2026-11-30). It is an *unofficial* client of an endpoint Microsoft ships for its browser; I found no Microsoft terms licensing this use, so treat as **prototype only** | `uv pip install edge-tts`; `edge-tts --voice tr-TR-EmelNeural --text "..." --write-media out.mp3`. Needs internet; no LiveKit plugin (a small custom `tts.TTS` would be needed, **U**) | https://github.com/rany2/edge-tts , https://pypi.org/pypi/edge-tts/json |
| **Google Cloud TTS** | Yes: 30 Chirp 3 HD voices, 5 Standard, 5 WaveNet for `tr-TR` (voice list, counted by table rows) | Chirp 3 HD is marked GA with bidirectional streaming "Yes" (V) | Chirp 3 HD is Google's newest tier | Commercial service. **Free monthly allowance:** 1M characters Chirp 3 HD, 4M Standard and WaveNet, 1M Neural2/Studio/Polyglot; **billing must be enabled** (a card) (V) | LiveKit plugin `livekit-plugins-google` (plugin list, V) | https://cloud.google.com/text-to-speech/pricing , https://cloud.google.com/text-to-speech/docs/list-voices-and-types |
| **Kokoro-82M** | **No.** Voices: American and British English, Japanese, Mandarin, Spanish, French, Hindi, Italian, Brazilian Portuguese (VOICES.md) | n/a | n/a | Apache-2.0 weights | n/a | https://huggingface.co/hexgrad/Kokoro-82M/raw/main/VOICES.md |
| **MeloTTS** | Not listed (no "Turkish" in the README language table) | n/a | n/a | MIT / MyShell | n/a | https://raw.githubusercontent.com/myshell-ai/MeloTTS/main/README.md |
| **F5-TTS** | Not listed (no "Turkish" in README) | n/a | n/a | Code MIT, **pretrained models CC-BY-NC** | n/a | https://raw.githubusercontent.com/SWivid/F5-TTS/main/README.md |
| **Kyutai TTS 1.6B** | **No**: English and French only (card) | Streaming model | n/a | Weights CC-BY 4.0 | n/a | https://huggingface.co/kyutai/tts-1.6b-en_fr |
| **Orpheus** (Canopy Labs) | No official Turkish (no "Turkish" in README; multilingual research collection not opened). A community PoC fine-tune exists, **but its own card reports mean WER 0.723, RTF 2.2 and "Not production-certified"** | RTF above 1 = slower than real time | Poor by the card's own numbers | Base model licence only referenced on the card | GPU job; not usable | https://huggingface.co/AbDhumal/Orpheus-3B-Turkish-TTS-v2 , https://developers.redhat.com/articles/2026/09/09/text-to-speech-for-any-language-fine-tuning-with-kubeflow-trainer-on-red-hat-openshift-ai |
| **NVIDIA MagpieTTS Multilingual 357M** | **No**: 12 languages (ar, de, en, es, fr, hi, it, ja, ko, pt, vi, zh) | Streaming, first audio 9 ms on RTX 4090 / 203 ms on CPU (NVIDIA, for its languages) | n/a | NVIDIA Open Model License | n/a | https://huggingface.co/nvidia/magpie_tts_multilingual_357m |
| **Qwen3-TTS** (0.6B/1.7B) | **No**: 10 languages, Turkish not among them | n/a | n/a | n/a | n/a | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base |
| **Fish Audio Drama 3** (MLX 4-bit) | mlx-audio README says "83 languages"; Turkish itself **U** (not seen on the card) | n/a | n/a | Fish Audio Community License (terms not read) | **Does not fit this Mac:** "about 26 GB peak memory" (card) vs 16 GB | https://huggingface.co/mlx-community/fish-audio-drama-3-4bit |
| **Cartesia Sonic-3.6** (cloud, in Section 3) | Yes, `tr` in the Sonic-3.6 snapshot of 2026-08-27 | Cloud streaming (not measured here, **U**) | What the repo uses today; quality not measured here | Commercial | Cloud | https://docs.cartesia.ai/build-with-cartesia/tts-models/latest |

**Bottom line for TTS.** Turkish-capable and permissively licensed: only Chatterbox V3 (MIT, but unsupported, unproven in Turkish). Turkish-capable and fast on CPU: Piper, but its only voice I could license-check is non-commercial. XTTS-v2 has an unreadable licence. Everything else with good reputation (Kokoro, MeloTTS, Kyutai, Magpie, Qwen3-TTS) does not speak Turkish. Verify by ear before committing.

---

## 3. Free tiers for a prototype (prices and limits read 2026-12-02)

| Service | Exact free allowance | Card needed? | Turkish | Source |
|---|---|---|---|---|
| **LiveKit Cloud, Build plan** | $0/mo. 1,000 agent session minutes, 5 concurrent agent sessions, 1 agent deployment, 1 free US number; **LiveKit Inference credits $2.50 (about 50 minutes)**. "For projects on the free Build plan, the included allowance acts as a hard cap... new requests fail rather than incurring overage" | **No** ("No credit card required") | Which Inference STT/TTS models speak Turkish: **not checked (U)**. The LiveKit multimodal turn detector lists Turkish among 14 languages (V) | https://livekit.com/pricing.md , https://docs.livekit.io/deploy/admin/quotas-and-limits/ , https://docs.livekit.io/agents/logic/turns/turn-detector/ |
| **Deepgram** | $200 free credit, "no minimums, no expiration" ≈ **43,000 Nova-3 minutes (700+ hours)**. Streaming Nova-3 monolingual $0.29/h after that | **No** | `tr` / `tr-TR` listed for Nova-3 on the language page. No accuracy number for Turkish in this run (**U**) | https://deepgram.com/pricing , https://developers.deepgram.com/docs/models-languages-overview |
| **Cartesia** | Free: **20K credits/month** + $1 prepaid agent usage. TTS costs 1 credit per character (about 750-800 credits per minute of audio), i.e. **~27 minutes of TTS a month** on the free plan; 2 concurrent requests | Not stated on the page (**U**) | Sonic-3.6 snapshot (2026-08-27) lists `tr`. Cartesia returns no word timestamps for Turkish `sonic` models, per this repo's README | https://cartesia.ai/pricing , https://docs.cartesia.ai/build-with-cartesia/tts-models/latest |
| **Google AI Studio (Gemini API) free tier** | Models marked "Free of charge" on the free tier include Gemini 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite, **3.5 Transcribe** and **Transcribe Live**, **3.8 Flash TTS** and Flash-Lite TTS, Live models. Pro-class and image models: "Not available" on free. **The per-model RPM/RPD numbers are only shown in AI Studio (login), not in the public docs (U)** | Billing is needed only to move to a paid tier (rate-limits doc), so the free tier needs no card (inferred) | The Gemini speech-generation doc lists **Turkish**. Transcribe and LLM quality for Turkish **U** | https://ai.google.dev/gemini-api/docs/pricing , https://ai.google.dev/gemini-api/docs/rate-limits.md.txt , https://ai.google.dev/gemini-api/docs/speech-generation.md.txt |
| **Groq** | A free tier exists (STT docs: 25 MB upload limit "for free tier"). The docs table is explicitly the **Developer plan base limits**: whisper-large-v3 and whisper-large-v3-turbo 20 RPM, 2K RPD, 7.2K audio-seconds/hour, 28.8K audio-seconds/day. **Exact free-plan limits are only in the console (U)**. Price after: whisper-large-v3-turbo $0.04/h | Not stated (**U**) | `whisper-large-v3-turbo` with `language="tr"`; Turkish accuracy = the Whisper rows in Section 1 (local run of the same weights, Groq's serving not measured) | https://console.groq.com/docs/rate-limits , https://console.groq.com/docs/speech-to-text |
| **OpenRouter free models** (`:free`) | 20 requests/minute; **50 requests/day** if you have bought less than $10 of credits, **1,000/day** at $10 or more | Not stated (**U**) | Model-dependent, not checked | https://openrouter.ai/docs/api/reference/limits.md |
| **Ollama Cloud** | The pricing page shows "Pay as you go: $0, pay per token for every cloud model"; Pro $20/mo includes $60 usage credits. **I found no free cloud-usage allowance (U)** | Account required; card **U** | Not checked | https://ollama.com/pricing , https://docs.ollama.com/cloud |
| **Google Cloud TTS** | Section 2: 1M chars Chirp 3 HD, 4M Standard/WaveNet per month | **Yes** (billing must be enabled) | Yes | https://cloud.google.com/text-to-speech/pricing |
| **edge-tts** | Unlimited and keyless, unofficial (Section 2) | No | Yes | https://github.com/rany2/edge-tts |

---

## 4. Open-source LiveKit server and the Agents classes that talk to local services

### 4.1 Server (no LiveKit Cloud account)

- Docs path (native, recommended on the Mac): `brew install livekit` then `livekit-server --dev`. Dev keys: **API key `devkey`, secret `secret`**, signal server on `127.0.0.1:7880`; add `--bind 0.0.0.0` to reach it from other devices (https://docs.livekit.io/transport/self-hosting/local).
- Docker image: **`livekit/livekit-server`** on Docker Hub, amd64 + arm64; `latest` = v1.13.11 (pushed 2026-10-25); license Apache-2.0 (https://hub.docker.com/r/livekit/livekit-server , https://github.com/livekit/livekit).
- **M, verified on this Mac:** `docker run -d --rm --name lk -p 17880:7880 -p 17881:7881 livekit/livekit-server:latest --dev --bind 0.0.0.0`. The log printed `starting in development mode ... {"API Key": "devkey", "API Secret": "secret"}`, `version 1.13.11`; `GET /` returned `200 OK`; a JWT signed with `devkey`/`secret` (HS256, `video.roomList`) to `POST /twirp/livekit.RoomService/ListRooms` returned `{"rooms":[]}`; a token signed with another secret returned **401**. The container was then stopped.
- Same thing as a compose file (validated with `docker compose config`, not started):

```yaml
services:
  livekit:
    image: livekit/livekit-server:v1.13.11
    command: ["--dev", "--bind", "0.0.0.0"]
    ports:
      - "7880:7880"      # HTTP / WebSocket signalling
      - "7881:7881"      # WebRTC over TCP
      - "7882:7882/udp"  # WebRTC over UDP
```

- **Not verified:** real WebRTC media through Docker Desktop on macOS. The log shows the server advertising its container address (`nodeIP 172.17.0.2`), which the host cannot reach; adding `--node-ip 127.0.0.1` is the likely fix but I did not test media. Use the native binary on the Mac.
- Agent environment (names are the ones in this repo's `.env.example`): `LIVEKIT_URL=ws://127.0.0.1:7880`, `LIVEKIT_API_KEY=devkey`, `LIVEKIT_API_SECRET=secret`. A test token: `lk token create --api-key devkey --api-secret secret --join --room my-first-room --identity user1 --valid-for 24h` (README).

### 4.2 Plugin classes (read in the installed `livekit-plugins-openai` **1.9.0** wheel, released with `livekit-agents` 1.9.0 on 2026-11-25; a 2.0.0b2 beta exists from 2026-11-18)

| Need | Class | Notes |
|---|---|---|
| Local LLM through Ollama | `openai.LLM.with_ollama(model="...", base_url="http://localhost:11434/v1")` (defaults `llama3.1` and that URL; sets `api_key="ollama"`) | Official guide https://docs.livekit.io/agents/models/llm/ollama (uses the OpenAI plugin). Other OpenAI-compatible LLMs: `openai.LLM(base_url=...)` |
| Local or self-hosted STT | `openai.STT(model="...", language="tr", base_url="http://127.0.0.1:8000/v1", api_key="x")` | `use_realtime` defaults to False for local model names, so it calls `audio.transcriptions.create` and is **non-streaming**; AgentSession needs a VAD (Silero) to cut utterances. `use_realtime=True` opens `{base_url}/realtime?intent=transcription&model=...` |
| Local or self-hosted TTS | `openai.TTS(model="...", voice="...", base_url="http://127.0.0.1:8880/v1", api_key="x")` | `TTSCapabilities(streaming=False)` (read in the source): it calls the HTTP speech endpoint per text chunk; that first audio therefore waits for a whole chunk is my inference (**U**) |
| Used outside an agent worker (tests, scripts) | wrap in `async with livekit.agents.utils.http_context.open():` | Otherwise the realtime STT raises "Attempted to use an http session outside of a job context" (**M**) |

---

## 5. Recommended default stacks

Priority is a Turkish-first path that works with no paid key, with cloud kept as the quality path.

### (a) MacBook M4, 16 GB, development

| Layer | Choice | Why / status |
|---|---|---|
| Media server | Native `livekit-server --dev` (`brew install livekit`) | Documented path; Docker verified for the API but not for media |
| STT | **Whisper large-v3-turbo on MLX** behind `mlx_audio.server` (or whisper.cpp with Metal), `use_realtime=False`, Silero VAD | Best verified Turkish accuracy that runs locally (12.9% ALL). Latency was 2.4-3.5 s per utterance under heavy load (**M**), so measure again on an idle machine. Server step **U** |
| STT, streaming experiment | NeMo-Speech.cpp + Nemotron 3.5 | Works on Metal and via `openai.STT(base_url=...)` non-streaming (**M**), but weak Turkish accuracy; keep as an experiment (section 7) |
| LLM | Ollama through `openai.LLM.with_ollama` | Verified wiring. **Which local model is good enough in Turkish: U.** Candidates in the Ollama library include `gemma4` (e2b, e4b, 12b, 26b, 31b, plus `cloud`); the repo preset uses `qwen3:8b`. Pick by running the repo's own scenarios, not by a model card |
| TTS | Local trial: **Chatterbox Multilingual V3** via mlx-audio (MIT), judged by ear; zero-key reference voice: **edge-tts `tr-TR-EmelNeural`** (0.89 s to first audio, unofficial); CPU fallback: Piper `tr_TR` (non-commercial voice) | There is no verified good + licensed + streaming local Turkish TTS |

### (b) Small Linux x86 server

| Layer | With a GPU | CPU only |
|---|---|---|
| Media server | `livekit/livekit-server` container or the Linux binary | same |
| STT | Speaches `:latest-cuda`, `Systran/faster-whisper-large-v3` or `deepdml/faster-whisper-large-v3-turbo-ct2`; Realtime API available (compatibility with LiveKit **U**) | Speaches `:latest-cpu` with `faster-whisper-medium` at best (16.1% ALL); `small` is 21.7% and I would not ship it for Turkish. Or a small streaming model: `oayk/zipformer-asr-turkish-v1` (Apache-2.0) / `mihuai/turkish-stt-66m-v2` (revenue-capped licence), neither with an OpenAI-compatible server yet (**U**) |
| TTS | Chatterbox V3 on the GPU (**U**), or paid Google Chirp 3 HD / Cartesia for production quality | Piper (GPL engine, non-commercial voice) for a prototype; cloud TTS for production |
| LLM | Ollama or any OpenAI-compatible server | same; CPU-only will be slow for 8B models (**U**) |
| Fallback chain | local, then Groq Whisper (free tier), then Deepgram | same |

---

## 6. What this means for the repo (read only; nothing in the repo was edited)

`src/cadence/providers/spec.py` (an untracked, in-progress directory in the working tree when I read it) defines a `local` preset: STT `local:Systran/faster-whisper-small`, LLM `ollama:qwen3:8b`, TTS `local:kokoro`; `settings.py` defaults `local_stt_url=http://127.0.0.1:8000/v1` (the Speaches port) and `local_tts_url=http://127.0.0.1:8880/v1`.

1. **`local:kokoro` cannot speak Turkish.** Kokoro's voice list has no Turkish (section 2). The preset would read Turkish text with a non-Turkish voice. Until a Turkish local TTS is chosen, the Turkish `local` chain needs a different TTS (Chatterbox V3 to be evaluated by ear, or Piper for prototypes).
2. **`faster-whisper-small` is the wrong default for Turkish:** 21.7% ALL / 26.3% CV17 versus 12.9% / 10.6% for large-v3-turbo. Use `large-v3-turbo` where the hardware allows (GPU or Apple silicon via MLX), `medium` on a CPU server.
3. The `ollama:qwen3:8b` default is untested for Turkish in this research.

---

## 7. Measurements I ran on this Mac (method and limits)

Scripts are kept in `agents/agt_mx25spb0_b4f732/local-speech-scripts/` of the Dot workspace (not in the repo). All runs under a load average of 14-17 from other jobs.

- **Test audio:** 4 Turkish sentences (44 words) synthesised with edge-tts (Emel and Ahmet voices), converted to 16 kHz mono WAV. This is clean synthetic speech: it says nothing about accents, noise or spontaneous talk.
- **NeMo-Speech.cpp v0.3.0 (Metal), `POST /v1/audio/transcriptions`, 4 sentences x 3 runs per condition:** WER 36.4% (34.1% with 0.6 s silence padded on both ends). Errors: first words clipped or mangled ("Merhaba, randevumu cuma" dropped; "Yarın sabah" became "Yenbah"), question particles glued ("uygunmu", "varmi", "edebilirmesiniz"), a city name (\"…'ya\") became a common word. Request latency median 0.39 s (min 0.27 s) for 5.5-6.5 s of audio. `nemo-speech doctor` reports `gpu Apple M4 (11.8 GiB)`.
- **API quirk on v0.3.0:** the OpenAI SDK's `model=` must equal the id returned by `GET /v1/models` (`.nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`) or be empty; the indexed name `nemotron-3.5` and the repo id returned 404 `unknown_model` although the docs on `main` say indexed names work.
- **mlx-whisper large-v3-turbo (library, not the server):** 15.9% WER on the same 4 sentences (digits written as numerals count as errors against spelled-out references), warm latency median 2.77 s (min 2.45 s) on an idle-looking run that still sat in a load average of 14.
- **LiveKit Agents 1.9.0 against NeMo-Speech.cpp:**
  - `openai.STT(base_url="http://127.0.0.1:18080/v1", model=<id>, language="tr").recognize(...)` **works**: returned `Siparişim henüz elime ulaşmadı, kargo takip numarasını kontrol edebilirmesiniz.` (non-streaming; `capabilities.streaming == False`).
  - `openai.STT(..., use_realtime=True).stream()` **connects and streams interim transcripts** (`streaming=True`, `interim_results=True`; first interim at 1.8 s), but the text was garbled (`Sipāşim henüzeli maulāšma ...`) and no final transcript arrived in 25 s.
  - **Cause, reproduced with a raw WebSocket client sending LiveKit's exact `session.update`:** LiveKit nests the audio rate (`session.audio.input.format.rate = 24000`), the NeMo server reads only a flat `session.update.session.sample_rate` and assumes 16 kHz, so 24 kHz audio is decoded at the wrong speed. With a second, flat `session.update` carrying `sample_rate: 24000` the final transcript was correct (`...kargo takip numarasını kontrol edebilirmesiniz`, `completed` event after commit). So the realtime path needs a small shim or a server-side default rate (**no such default found, U**).
- **edge-tts:** 6 runs of `tr-TR-EmelNeural`, 67-character sentence: first audio chunk 1.16, 0.78, 0.93, 0.80, 1.05, 0.85 s.
- **LiveKit server in Docker:** section 4.1.

---

## 8. Open questions I could not verify

1. Real Turkish quality of Chatterbox V3 (and its time-to-first-audio on M4 / GPU): no source measures it; needs a listening test.
2. Commercial terms of XTTS-v2 (CPML text unreachable) and of Piper `fahrettin` / `fettah` voices (licences not read), and of Fish Audio Community License.
3. Whether Speaches' Realtime WebSocket works with LiveKit's `use_realtime=True` (I only proved it for NeMo-Speech.cpp, and only with a shim).
4. M4 latency for whisper.cpp, Speaches on CPU, and the `mlx_audio.server` HTTP path on an *idle* machine.
5. Whether `whisper-server --inference-path /v1/audio/transcriptions` accepts the OpenAI SDK's multipart fields unchanged.
6. Which Turkish-capable local LLM fits 16 GB with acceptable tool-calling; the `qwen3:8b` / `gemma4` choice needs the repo's own scenarios.
7. Free-plan numeric limits for Gemini and Groq (only visible after login); whether Cartesia, Groq and OpenRouter free tiers need a card; whether Ollama Cloud has any free usage; which LiveKit Inference models cover Turkish.
8. Whether Microsoft permits production use of the Edge read-aloud endpoint through edge-tts (I found no licence text).
9. Real WebRTC media through Docker Desktop on macOS.
10. TurkASR-Bench is one maintainer's benchmark and its serving hardware for RTF is not specified; the paper that motivated it (arXiv 2611.18653, ITU, July 2026) warns that fine-tuned Turkish Whisper variants can lose robustness against the base model, so I did not recommend any fine-tune.

---

## 9. Verification: sources actually opened (all 2026-12-02)

STT: speaches README, speaches.ai installation / speech-to-text / text-to-speech / realtime pages, GitHub API for speaches (licence, stars, push date, latest release); whisper.cpp README + `examples/server/README.md` + GitHub API; mlx-whisper PyPI JSON + mlx-examples README; mlx-audio README + GitHub API; HF cards for `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/canary-1b-v2`, `nvidia/nemotron-3.5-asr-streaming-0.6b`, `mihuai/turkish-stt`, `mihuai/turkish-stt-66m-v2` (+ its `LICENSE`), `oayk/zipformer-asr-turkish-v1`; NeMo-Speech.cpp README, `docs/api.md`, `docs/server.md`, `docs/install.md`, `docs/cli.md`, `BENCHMARK.md`, release assets; TurkASR-Bench `README.md` and `turkasr_bench.json`; arXiv 2611.18653 (abstract); OpenAI Whisper README and paper PDF (table text could not be parsed reliably, so no Whisper-paper WER is quoted).
TTS: HF cards `hexgrad/Kokoro-82M` + `VOICES.md`, `ResembleAI/chatterbox`, `mlx-community/chatterbox-multilingual-v3`, `coqui/XTTS-v2`, `kyutai/tts-1.6b-en_fr`, `nvidia/magpie_tts_multilingual_357m`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `mlx-community/fish-audio-drama-3-4bit`, `AbDhumal/Orpheus-3B-Turkish-TTS-v2`, `rhasspy/piper-voices` (tr_TR tree + MODEL_CARD + README), `speaches-ai/piper-tr_TR-fahrettin-medium`; GitHub READMEs/APIs for Chatterbox, MeloTTS, F5-TTS, Orpheus-TTS, OHF-Voice/piper1-gpl, idiap/coqui-ai-TTS, rany2/edge-tts (+ LICENSE); edge-tts PyPI JSON; Red Hat Developer article (2026-09-09); Google Cloud TTS pricing and voice list pages; Gemini speech-generation doc.
Free tiers: livekit.com/pricing and `pricing.md`; LiveKit quotas page; Deepgram pricing and language pages; Cartesia pricing and models pages; Gemini pricing, rate-limits (`.md.txt`); Groq rate-limits and speech-to-text docs; OpenRouter limits (`.md`); Ollama cloud docs and pricing; Ollama `gemma4` library page.
LiveKit: docs "Running LiveKit locally", Ollama LLM guide, turn-detector page, Groq STT and Google TTS pages (existence), `livekit/livekit` README and release API, Docker Hub tags API, `livekit/agents` plugin list; source of `livekit-plugins-openai` 1.9.0 (installed from PyPI into a scratch directory) and of `main`; PyPI JSON for `livekit-agents` and `livekit-plugins-openai`.
Repo (read only): `.env.example`, `README.md`, `docs/ARCHITECTURE.md`, `src/cadence/providers/{build,spec}.py`, `settings.py`. I did **not** read `.env`.

Commands run: `docker run ... livekit/livekit-server:latest --dev --bind 0.0.0.0` + curl + signed-JWT `ListRooms` (200 and 401 checks); `docker compose config`; `edge-tts --list-voices` and a 6-run first-audio timing; NeMo-Speech.cpp v0.3.0 download with `shasum -a 256` check, `doctor`, `pull`, `serve`, 12 transcription requests, LiveKit `recognize()` and `stream()` tests, raw WebSocket replay at 16 kHz and 24 kHz (with and without the flat `sample_rate`); `mlx_whisper` run on the same audio. All temporary servers and containers were stopped and the scratch directories (`/tmp/rd-*`, including the 707 MiB model) were deleted afterwards.
