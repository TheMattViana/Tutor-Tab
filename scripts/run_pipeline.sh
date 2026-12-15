#!/usr/bin/env bash
# CLOUD (Claude Code). Run every extractor on the Whisper transcripts that have features,
# ground each against the Basic Pitch notes, then summarize. LLM calls are cached, so reruns
# only pay for new videos.
# Usage: bash scripts/run_pipeline.sh [--model claude-haiku-5-5]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_ARGS=("$@")

python -m tutortab.rules --from whisper
python -m tutortab.ground rules
for s in zeroshot fewshot fewshot_ctx; do
  python -m tutortab.llm_extract "$s" --from whisper "${MODEL_ARGS[@]}"
done
for d in outputs/extractions/*/; do
  name=$(basename "$d")
  case "$name" in *-captions|rules) continue ;; esac
  python -m tutortab.ground "$name"
done
python -m tutortab.summary
if ls annotations/gold/*.jsonl >/dev/null 2>&1; then
  for d in outputs/grounding/*/; do python -m tutortab.evaluate "$(basename "$d")" --grounded > /dev/null; done
  echo "gold scores written to results/*.json"
fi
