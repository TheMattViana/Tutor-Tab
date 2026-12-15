#!/bin/sh
# CHAIN="cond:seed ..." : train (env7, r6_cleanAB recipe; skipped if done) + tune + select_f1 + v2 fixed-offset dev eval
#   + band-mix sweeps on v1 and v3 (v3 after V3DONE)
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; E=outputs/cache/listening/eval_v2
for cs in $CHAIN; do c=${cs%:*}; s=${cs#*:}; run=$c-s$s
  if ! grep -q TUNEDONE $R/listen_tune_$run.log 2>/dev/null; then
    ( . $R/env7.sh
      /usr/bin/time -l $P scripts/train_listen.py train --cond $c --seed $s --workers 0 --minutes 2400 --max-epochs 60 >> $R/listen_$run.log 2>&1
      /usr/bin/time -l $P scripts/train_listen.py tune --cond $c --seed $s > $R/listen_tune_$run.log 2>&1 && echo TUNEDONE >> $R/listen_tune_$run.log ) || exit 1
  fi
  if ! grep -q EVALDONE $R/eval_$run.log 2>/dev/null; then
    ( . $R/env8.sh; python3 scripts/listen_select_f1.py > /dev/null && \
      $P scripts/listen_eval_v2.py --split dev --dets $run@f1 --refs raw --out $E/dev_audit8_fix0_$run > $R/eval_$run.log 2>&1 && \
      $P scripts/bandmix.py sweep --runs $run=models/listening/$run --out outputs/cache/bandmix/sweep_$run.json >> $R/eval_$run.log 2>&1 && \
      echo EVALDONE >> $R/eval_$run.log ) || exit 1
  fi
  while ! grep -q V3DONE $R/mix_chains.done 2>/dev/null; do sleep 60; done
  if ! grep -q V3DONE $R/eval3_$run.log 2>/dev/null; then
    ( . $R/env8.sh; BANDMIX_SET=v3 $P scripts/bandmix.py sweep --runs $run=models/listening/$run --out outputs/cache/bandmix/sweep3_$run.json > $R/eval3_$run.log 2>&1 && \
      echo V3DONE >> $R/eval3_$run.log ) || exit 1
  fi
  echo "RUNDONE $run" >> $R/mix_chains.done
done
