# Cloud Turkish TTS as a quality bar (never the default path)

Measured 2026-12-02 from the author's Mac, load average 6.0, `local/tts/bench_cloud_reference.py`, through LiveKit Inference with the project's own key (no extra vendor account). First audio = time from the call to the first audio chunk, warm (one throw-away render first), one sentence each, so the numbers are single samples, not medians: the sample is too small for ranking close values.

| Voice | First audio ms, five sentences | Streams | Notes |
|---|---|---|---|
| `cartesia/sonic-3` default | 137, 136, 190, 141, 144 (median 141) | yes | the voice the cloud path uses today |
| `cartesia/sonic-3`, voice id `fa7bfcdc-…` (named "Leyla" on Cartesia's Turkish page) | 133, 219, 134, 180, 160 (median 160) | yes | the id comes from a third-party list; the gateway accepted it, whether it is that voice is not verified |
| `cartesia/sonic-3`, voice id `c1cfee3d-…` ("Taylan") | 134, 146, 136, 173, 140 (median 140) | yes | same caveat |
| `cartesia/sonic-3.6` default | 164, 124, 162, 115, 124 (median 124) | yes | newer snapshot; the installed LiveKit type list stops at 3.5 but the gateway accepts the string |
| `inworld/inworld-tts-2` default | 236, 224, 223, 227, 258 (median 227) | yes | |
| `inworld/inworld-tts-2-flash` default | 209, 197, 197, 197, 209 (median 197) | yes | |
| `xai/tts-1` default | 421, 333, 244, 249, 259 (median 259) | yes | |

ElevenLabs was not measured: it is no longer served by LiveKit Inference and no key exists.

Listening files: local listening files (not published) (`<voice>_ilk-ses-<ms>ms_<NN>.wav`, NN = sentence 01 to 05). Naturalness is judged by the author by ear; nothing here says which voice sounds best.
