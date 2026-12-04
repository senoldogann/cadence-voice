#!/usr/bin/env sh
# Downloads the speech models of the `local` profile into the Speaches server (compose.yaml).
# One time only; the models stay in the hf-hub-cache volume. Keep the ids in step with
# PROFILES["local"] in src/cadence/providers/spec.py (a test checks it).
set -eu

base="${CADENCE_LOCAL_STT_URL:-http://127.0.0.1:8000/v1}"
stt_model="${STT_MODEL:-Systran/faster-whisper-small}"
tts_model="${TTS_MODEL:-speaches-ai/piper-tr_TR-dfki-medium}"

for model in "$stt_model" "$tts_model"; do
  echo "downloading $model"
  curl --fail --silent --show-error --max-time 900 -X POST "$base/models/$model"
  echo
done
