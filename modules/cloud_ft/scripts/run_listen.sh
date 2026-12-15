#!/bin/sh
# Listening model: every training run in sequence (train -> tune on dev -> notes on test), resumable.
#   caffeinate -i sh scripts/run_listen.sh "gs_aug_screen:0 gs_aug:0 gs:0 gs_aug_screen:1 gs_aug_screen:2" [minutes]
# Logs: outputs/cache/runlogs/listen_<cond>-s<seed>.log
cd "$(dirname "$0")/.." || exit 1
PY=../Guitar-Transcript-App/.venv/bin/python
MIN=${2:-45}
for job in $1; do
  c=${job%%:*}; s=${job##*:}
  L=outputs/cache/runlogs/listen_${c}-s${s}.log
  for step in train tune test; do
    PYTHONPATH=src $PY -u -W ignore scripts/train_listen.py $step --cond "$c" --seed "$s" --minutes "$MIN" >> "$L" 2>&1 || { echo "FAILED $c s$s $step" >> "$L"; break; }
  done
  echo "JOB DONE $c s$s" >> "$L"
done
