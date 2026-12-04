# Providers: how many keys do you really need?

A voice agent talks to three kinds of services, and Cadence treats each as replaceable:

| Job | What it does | Vendors you can chain |
|---|---|---|
| **STT** (speech to text) | Turns the caller's audio into words | LiveKit Inference, Deepgram, OpenAI, a local server |
| **LLM** (language model) | Decides what to say | LiveKit Inference, Anthropic, OpenAI, Ollama |
| **TTS** (text to speech) | Speaks the answer | LiveKit Inference, Cartesia, OpenAI, a local server |

Next to them sits the **transport**: LiveKit (cloud project or your own server) carries the audio between the caller and the worker.

## Is depending on many API keys healthy?

No, if each key is a hard requirement. Every required vendor is another outage that ends your calls, another bill, another place where your callers' speech is sent, and another account to set up before anything runs. A system that needs five keys has five single points of failure.

Cadence is built so that keys are **redundancy**, not requirements:

1. **One key is enough to start.** A LiveKit Cloud project (free plan) connects the worker and, through *LiveKit Inference*, serves speech-to-text, a language model and text-to-speech with that one key. The free plan includes $2.50 of inference credit, roughly 50 minutes of conversation by LiveKit's estimate ([pricing](https://livekit.com/pricing/inference), checked 2026-12-02), with 5 concurrent STT and TTS connections.
2. **A chain per job, not a vendor.** `CADENCE_LLM="inference:openai/gpt-4.1-mini, anthropic:claude-haiku-5-5"` means: use the first provider that has credentials; if it fails mid-call, move to the next, and come back when it recovers (LiveKit's `FallbackAdapter`; the worker logs `llm provider openai/gpt-4.1-mini is unavailable; using the next one` and `... is available again`). A provider that fails hard costs almost nothing; one that hangs costs LiveKit's attempt timeout (5 s for a language model, 10 s for speech-to-text) once, before the next entry takes over.
3. **Missing keys are skipped, not fatal.** The default chains list every provider worth having. With only the LiveKit key they all collapse to LiveKit Inference; each key you add later becomes failover or a faster first choice without touching any code.
4. **A local profile** where nothing leaves the machine (below).
5. **`cadence-doctor`** tells you which of this is true on your machine right now, before a call does.

## Chains

A chain is `vendor:model` entries separated by commas. Only the first colon separates the vendor, so models with colons (`ollama:qwen3:8b`) and slashes (`inference:deepgram/nova-3`) work. The explicit setting wins; when it is empty the profile's chain is used.

| Vendor | Kinds | Credentials (environment) | Notes |
|---|---|---|---|
| `inference` | STT, LLM, TTS | `LIVEKIT_INFERENCE_API_KEY` and `LIVEKIT_INFERENCE_API_SECRET`; or, when `LIVEKIT_URL` is a `*.livekit.cloud` host, the project's own `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` | Model names are LiveKit's (`deepgram/nova-3`, `openai/gpt-4.1-mini`, `cartesia/sonic-3`, ...). Listed in `livekit.agents.inference`. A self-hosted LiveKit server has no inference service and its `devkey` is rejected (401), so with one you need the explicit pair from a LiveKit Cloud project, or no `inference` entries. |
| `deepgram` | STT | `DEEPGRAM_API_KEY` | `nova-3` handles Turkish. |
| `cartesia` | TTS | `CARTESIA_API_KEY` | `sonic-3`; `CADENCE_TTS_VOICE` is a Cartesia voice id. |
| `anthropic` | LLM | `ANTHROPIC_API_KEY` | e.g. `claude-haiku-5-5`. |
| `openai` | STT, LLM, TTS | `OPENAI_API_KEY` | Also works with `OPENAI_BASE_URL` for any OpenAI-compatible LLM endpoint. |
| `ollama` | LLM | none | Your own Ollama; `CADENCE_OLLAMA_URL` (default `http://127.0.0.1:11434/v1`). |
| `local` | STT, TTS | none | An OpenAI-compatible transcription or speech server: `CADENCE_LOCAL_STT_URL`, `CADENCE_LOCAL_TTS_URL`, `CADENCE_LOCAL_TTS_VOICE`. |

Profiles supply the default chains:

| Profile | STT | LLM | TTS |
|---|---|---|---|
| `cloud` (default) | `deepgram:nova-3`, `inference:deepgram/nova-3` | `inference:openai/gpt-4.1-mini`, `anthropic:claude-haiku-5-5`, `openai:gpt-4.1-mini` | `cartesia:sonic-3`, `inference:cartesia/sonic-3` |
| `local` | `local:Systran/faster-whisper-small` | `ollama:gemma3:4b` | `local:speaches-ai/piper-tr_TR-dfki-medium` |

Why this order in `cloud`: for speech, your own provider accounts come first because they bill your credit (Deepgram gives $200 to new accounts) and LiveKit Inference is the zero-setup safety net. For the language model the order follows measured time to first token, because first-audio latency is mostly that number.

Adding a vendor: one factory function and one line in `REGISTRY` (`providers/build.py`), its credentials in `CREDENTIALS` and its name in `VENDORS` (`providers/spec.py`). A test fails if a vendor has no factory.

## Running without any cloud service

The `local` profile sends nothing to a vendor: an open-source LiveKit server carries the audio, one Speaches server does speech-to-text (faster-whisper) and text-to-speech (Piper), and Ollama runs the language model.

```bash
make local-up                         # LiveKit server (dev keys) + Speaches, downloads the speech models
ollama pull gemma3:4b                 # the language model
cp deploy/local/env.local .env        # LIVEKIT_URL=ws://127.0.0.1:7880, devkey/secret, CADENCE_PROFILE=local
make doctor LIVE=1
make dev                              # the worker; make web for the demo page
```

What was checked on 2026-12-02 on an Apple M4 with 16 GB that was busy with other work (load average 14 to 35):

| Piece | Result |
|---|---|
| Open-source LiveKit server (`livekit/livekit-server:v1.13.11` in Docker, `--node-ip 127.0.0.1`) | A synthetic caller joined, ICE connected and the agent greeted and answered through it, with cloud speech providers behind it. The first attempt of two did not get a job dispatched ("no servers available") and was not investigated further. |
| Ollama `gemma3:4b` | Answered in Turkish; first token 1.4 to 1.6 s warm (22 s on the cold first request, which loads the model). |
| Speaches STT, `Systran/faster-whisper-small` | Transcribed the Turkish probe phrase exactly (verified with `curl`, not through the plugin). **Took 25 to 38 s for 4 s of audio** inside Docker on that busy machine, so the plugin path (`make doctor LIVE=1`) timed out; `deepdml/faster-whisper-large-v3-turbo-ct2` did not finish in 300 s and also timed out through the plugin. |
| Speaches TTS, Piper `tr_TR-dfki-medium` | Produced intelligible 4 s Turkish audio in 7 to 15 s on that machine. |

So the wiring is in place and the answers are correct, but the speech models are far too slow on a CPU-only Docker VM that shares a busy laptop; the numbers are an upper bound, not a benchmark, and they were not re-measured on an idle machine or a GPU. For real-time speech locally you want a Linux host with a GPU (`ghcr.io/speaches-ai/speaches:latest-cuda`, then set `CADENCE_STT=local:deepdml/faster-whisper-large-v3-turbo-ct2`) or, on a Mac, an Apple-silicon native Whisper server such as `mlx_audio.server`.

Limits you should know before choosing it (details and sources in [research/local-and-free-speech-stack.md](research/local-and-free-speech-stack.md)):

- **No good, licensed, streaming Turkish TTS runs locally.** Kokoro, Kyutai, Magpie and Qwen3-TTS do not speak Turkish. Piper's only Turkish voice with a published licence (`dfki`) is **CC BY-NC-SA, non-commercial**; the other two Turkish voices were removed from the official voice repository at their contributors' request. Chatterbox Multilingual V3 (MIT, lists Turkish) is untested here. For a commercial product use a cloud TTS (Cartesia, Google Chirp 3 HD) and keep `local` for development, privacy trials and offline demos.
- Local Turkish STT is good enough (Whisper large-v3-turbo scored 12.9% word error rate against 21.7% for `small` on a public Turkish benchmark) but every system scores 55 to 90% on spontaneous dialogue, so design prompts for transcription errors.
- The Speaches text-to-speech endpoint is not streaming, so the first audio waits for a whole sentence.
- `--dev` LiveKit keys (`devkey` / `secret`) are for your own machine only.

## Checking your setup

```bash
make doctor            # what would run, which keys are missing, do local servers answer
make doctor LIVE=1     # plus one small real request per provider (uses a little credit)
```

Live output on the development machine, 2026-12-02 (only the LiveKit, Deepgram and Anthropic keys present):

```
  ✓ LLM anthropic:claude-haiku-5-5: first output 792 ms, answered in 903 ms
  ✓ LLM inference:openai/gpt-4.1-mini: first output 671 ms, answered in 868 ms
  ✓ TTS inference:cartesia/sonic-3: first output 430 ms, 3.5 s of audio
  ✓ STT deepgram:nova-3: understood 89% of the words of the TTS loopback
  ✓ STT inference:deepgram/nova-3: understood 100% of the words of the TTS loopback
```

The loopback speaks the locale's `probe_phrase` through the TTS and asks every STT provider to transcribe it, which proves the credentials, the network path and the language setting. It says nothing about accuracy on a noisy microphone.

## Choosing the language model by measurement

First-audio latency is mostly the model's time to first token. `tools/measure_llm_ttft.py` times candidates with the locale's real persona prompt over one connection:

```bash
uv run python tools/measure_llm_ttft.py anthropic:claude-haiku-5-5 inference:openai/gpt-4.1-mini inference:google/gemini-2.5-flash-lite
```

Measured 2026-12-02 from a laptop that was busy with other work (warm median of three requests after one cold request; your numbers will differ, so measure where the worker runs):

| Model | Cold | Warm median |
|---|---|---|
| `inference:google/gemini-2.5-flash-lite` | 414 ms | 395 ms |
| `inference:openai/gpt-4.1-mini` | 668 ms | 475 ms |
| `anthropic:claude-haiku-5-5` | 2053 ms | 1751 ms (an earlier run with a different question: 537 ms) |

The Anthropic figures varied a lot between runs while GPT-4.1-mini stayed steady, which is why `cloud` puts LiveKit Inference's GPT-4.1-mini first and keeps Claude as the failover. If you prefer Claude's Turkish, set `CADENCE_LLM=anthropic:claude-haiku-5-5, inference:openai/gpt-4.1-mini` and accept the latency.

## Where your callers' audio and words go

| Vendor | What it receives |
|---|---|
| LiveKit (Cloud or self-hosted) | The call's audio (transport). The observability setting of a LiveKit Cloud project can also store traces, transcripts and audio: **disable it** unless callers consented (the project created for this repository has it disabled). |
| `inference` | Audio (STT), the conversation text (LLM), the answer text (TTS), forwarded by LiveKit to the model vendor |
| `deepgram`, `cartesia`, `anthropic`, `openai` | Only the part of the pipeline you route to them: audio, conversation text or answer text |
| `ollama`, `local` | Nothing leaves your network |

Tell callers they are talking to an AI and get consent before recording (GDPR / KVKK). Cadence's own recorder (`CADENCE_RECORD_EVENTS_PATH`) writes transcripts to disk; see the README's Privacy section.
