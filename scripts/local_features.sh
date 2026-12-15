#!/usr/bin/env bash
# LOCAL ONLY (Antigravity / laptop). Word-timestamped transcript + Basic Pitch notes + chroma.
# Decodes a temporary 22.05 kHz mono WAV from data/audio/<id>.* and deletes it afterwards.
# Usage: scripts/local_features.sh <youtube_video_id>
# Env:
#   ASR_BACKEND  mlx (default on Apple Silicon) | whisperx (default elsewhere)
#   WHISPER_MODEL default: mlx-community/whisper-large-v3-turbo (mlx) / large-v3 (whisperx)
#   DEVICE, COMPUTE  whisperx only (cuda|cpu, float16|int8)
set -euo pipefail
ID="$1"
SRC=$(ls data/audio/"${ID}".* 2>/dev/null | head -1 || true)
[ -n "$SRC" ] || { echo "missing data/audio/${ID}.*, run local_download.sh first"; exit 1; }
mkdir -p data/transcripts/whisperx data/notes data/chroma

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
WAV="$TMP/${ID}.wav"
ffmpeg -v error -y -i "$SRC" -ac 1 -ar 22050 "$WAV"

if [ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ]; then DEFAULT_BACKEND=mlx; else DEFAULT_BACKEND=whisperx; fi
BACKEND="${ASR_BACKEND:-$DEFAULT_BACKEND}"

# 1) Transcript with word-level timestamps -> data/transcripts/whisperx/<id>.json
#    (folder name kept for both backends; JSON has segments[].words[] with start/end)
# condition-on-previous-text False: stops Whisper from looping on "Music" once it starts.
run_mlx() {
  mlx_whisper "$WAV" --model "$1" --language en --word-timestamps True \
    --condition-on-previous-text False --hallucination-silence-threshold 2 \
    --output-format json --output-dir data/transcripts/whisperx
}
if [ "$BACKEND" = mlx ]; then
  MODEL="${WHISPER_MODEL:-mlx-community/whisper-large-v3-turbo}"
  run_mlx "$MODEL"
  # Check against YouTube captions; retry once with the full (non-turbo) model if degenerate.
  if ! python -m tutortab.asr_check -- "$ID"; then
    echo "retrying ASR with mlx-community/whisper-large-v3-mlx"
    run_mlx mlx-community/whisper-large-v3-mlx
    python -m tutortab.asr_check -- "$ID" || { echo "ASR degenerate after retry"; exit 3; }
  fi
else
  MODEL="${WHISPER_MODEL:-large-v3}"
  if [ -z "${DEVICE:-}" ]; then
    python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" && DEVICE=cuda || DEVICE=cpu
  fi
  COMPUTE="${COMPUTE:-$([ "$DEVICE" = cpu ] && echo int8 || echo float16)}"
  whisperx "$WAV" --model "$MODEL" --language en --device "$DEVICE" --compute_type "$COMPUTE" \
    --output_format json --output_dir data/transcripts/whisperx
  python -m tutortab.asr_check -- "$ID" || { echo "ASR degenerate"; exit 3; }
fi

# 2) Basic Pitch: note events CSV
basic-pitch "$TMP" "$WAV" --save-note-events
mv "$TMP/${ID}_basic_pitch.csv" "data/notes/${ID}.csv"

# 3) Beat-synced chroma for structure analysis
python scripts/local_chroma.py --audio "$WAV" -- "$ID"   # "--": IDs may start with "-"

echo "done: transcript, notes, chroma for ${ID} (asr=$BACKEND)"
