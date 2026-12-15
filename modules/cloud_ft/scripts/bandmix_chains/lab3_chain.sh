#!/bin/sh
# Label round v3 (gta-data c594735; env9.sh: snap_c594735, time_fix_r9.json, fixed offset, caches tagged _lab3).
#   STEP=rescore WIN=<cond> [WSEEDS="0 1 2"] : the v1/v2-trained baselines re-scored on the v3 dev references
#       (r6 export = r6_cleanAB-s1@0.93, r6_cleanAB s0-2, r6_cleanAB_syn30v3 s0-2, the winner's seeds, Basic Pitch)
#   STEP=train   WIN=<cond> SEEDS="0 1 2"     : <WIN>_lab3 trained + tuned + scored on v3 (same recipe and budget)
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; E=outputs/cache/listening/eval_v2; FIX=outputs/cache/listening/time_fix_r9.json
score() {   # $1 = detector spec
  o=$E/dev_lab3_$1
  grep -q SCOREDONE $R/lab3_score_$1.log 2>/dev/null && return 0
  ( . $R/env9.sh; [ -n "$NT" ] && export OMP_NUM_THREADS=$NT MKL_NUM_THREADS=$NT VECLIB_MAXIMUM_THREADS=$NT
    python3 scripts/listen_select_f1.py > /dev/null && \
    $P scripts/listen_eval_v2.py --split dev --dets $1 --refs raw --out $o > $R/lab3_score_$1.log 2>&1 && \
    $P scripts/listen_audit_table.py $o.files.jsonl --registry-fix $FIX --out $o.table.json >> $R/lab3_score_$1.log 2>&1 && \
    echo SCOREDONE >> $R/lab3_score_$1.log )
}
if [ "$STEP" = rescore ]; then
  for d in r6_cleanAB-s1@0.93 r6_cleanAB-s0@f1 r6_cleanAB-s1@f1 r6_cleanAB-s2@f1 r6_cleanAB_syn30v3-s0@f1 r6_cleanAB_syn30v3-s1@f1 \
           r6_cleanAB_syn30v3-s2@f1 $(for k in ${WSEEDS:-0 1 2}; do echo $WIN-s$k@f1; done) basic_pitch; do
    score $d || exit 1
  done
  echo "LAB3RESCORED $WIN" >> $R/mix_chains.done
elif [ "$STEP" = train ]; then
  for s in $SEEDS; do run=${WIN}_lab3-s$s
    if ! grep -q TUNEDONE $R/listen_tune_$run.log 2>/dev/null; then
      ( . $R/env9.sh
        /usr/bin/time -l $P scripts/train_listen.py train --cond ${WIN}_lab3 --seed $s --workers 0 --minutes 2400 --max-epochs 60 >> $R/listen_$run.log 2>&1
        /usr/bin/time -l $P scripts/train_listen.py tune --cond ${WIN}_lab3 --seed $s > $R/listen_tune_$run.log 2>&1 && echo TUNEDONE >> $R/listen_tune_$run.log ) || exit 1
    fi
    score $run@f1 || exit 1
    for v in v1 v3; do f=outputs/cache/bandmix/sweep$([ $v = v3 ] && echo 3)_$run.json
      [ -f $f ] || ( . $R/env8.sh; BANDMIX_SET=$v $P scripts/bandmix.py sweep --runs $run=models/listening/$run --out $f >> $R/lab3_sweep_$run.log 2>&1 ) || exit 1
    done
    echo "RUNDONE $run" >> $R/mix_chains.done
  done
fi
