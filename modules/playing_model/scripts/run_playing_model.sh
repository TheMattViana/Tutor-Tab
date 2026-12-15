#!/bin/bash
# Background driver for the playing-model runs (resumable: finished runs are skipped, unfinished ones resume
# from their last epoch). Usage: caffeinate -i scripts/run_playing_model.sh main|lopo [jobs]
set -u
cd "$(dirname "$0")/.."
PY=${PY:-../Guitar-Transcript-App/.venv/bin/python}
export PYTHONPATH=src
JOBS=${2:-6}
case "$1" in
  main)
    for v in c d c_noise d_bp; do for s in 0 1 2; do echo "$v $s"; done; done |
      xargs -P "$JOBS" -L 1 sh -c 'PYTHONPATH=src '"$PY"' -W ignore scripts/train_playing_model.py nn --variant $0 --seed $1 --threads 2 > outputs/cache/runlogs/pm_main_$0_s$1.log 2>&1; echo "finished $0 s$1 exit $?"'
    ;;
  lopo)
    "$PY" -W ignore scripts/train_playing_model.py lopo --variant "${3:-d}"
    ;;
esac
