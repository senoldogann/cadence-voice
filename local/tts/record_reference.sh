#!/bin/sh
# Record a 30 s voice reference from the default microphone (mono, 24 kHz, 16-bit WAV).
#   sh local/tts/record_reference.sh [output.wav] [seconds]
# Default output: ~/Dot-voice/owner_reference.wav (outside the repo: it is a personal voice).
# Another microphone: list devices with `ffmpeg -f avfoundation -list_devices true -i ""`
# and run with MIC=":1" (the number after the colon is the audio device index).
# Read the text in docs/research/local-voice/reference-reading.md at a calm, natural pace.
set -eu
OUT="${1:-$HOME/Dot-voice/owner_reference.wav}"
SECS="${2:-30}"
MIC="${MIC:-:default}"
mkdir -p "$(dirname "$OUT")"
echo "Recording $SECS s in 3 seconds. Quiet room, microphone 20 cm away. Start reading when it says GO." >&2
sleep 3
echo "GO" >&2
ffmpeg -hide_banner -loglevel error -y -f avfoundation -i "$MIC" -t "$SECS" -ac 1 -ar 24000 -c:a pcm_s16le "$OUT"
echo "Saved: $OUT" >&2
ffmpeg -hide_banner -i "$OUT" -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume" >&2 || true
