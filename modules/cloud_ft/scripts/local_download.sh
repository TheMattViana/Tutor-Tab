#!/usr/bin/env bash
# LOCAL ONLY (Antigravity / laptop). Downloads audio + English captions for one video.
# Audio is kept in its native compressed format (m4a/webm, ~1 MB/min) to save disk;
# local_features.sh decodes a temporary WAV when it needs one.
# Usage: scripts/local_download.sh <youtube_video_id>
# Prints the duration in seconds on the last line.
set -euo pipefail
ID="$1"
URL="https://www.youtube.com/watch?v=${ID}"
mkdir -p data/audio data/transcripts/youtube

# Audio: best audio stream, no re-encode (gitignored)
if ! ls data/audio/"${ID}".* >/dev/null 2>&1; then
  # --remote-components: lets yt-dlp fetch its JS challenge solver (avoids HTTP 403 on some videos)
  yt-dlp --remote-components ejs:github -f "bestaudio[ext=m4a]/bestaudio" -o "data/audio/%(id)s.%(ext)s" "$URL" \
    || yt-dlp -f "bestaudio[ext=m4a]/bestaudio" -o "data/audio/%(id)s.%(ext)s" "$URL"
fi

# Captions: original-language auto captions first, else manual English. Missing captions are not fatal.
CAP="data/transcripts/youtube/${ID}"
if ! ls "${CAP}".*.vtt >/dev/null 2>&1; then
  yt-dlp --skip-download --write-auto-subs --sub-langs en-orig --sub-format vtt -o "${CAP}.%(ext)s" "$URL" || true
  if ! ls "${CAP}".*.vtt >/dev/null 2>&1; then
    yt-dlp --skip-download --write-subs --sub-langs "en,en-US,en-GB" --sub-format vtt -o "${CAP}.%(ext)s" "$URL" \
      || echo "no captions for $ID"
  fi
fi

AUDIO=$(ls data/audio/"${ID}".* | head -1)
ffprobe -v error -show_entries format=duration -of csv=p=0 "$AUDIO"
