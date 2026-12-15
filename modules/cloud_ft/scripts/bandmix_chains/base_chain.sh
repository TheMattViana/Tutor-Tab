#!/bin/sh
# r6_cleanAB baseline seeds rescored in this worktree: env7 dev probabilities (as tune caches them), v2 fixed-offset eval, band-mix sweep
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; E=outputs/cache/listening/eval_v2
for s in 1 0 2; do run=r6_cleanAB-s$s
  grep -q EVALDONE $R/eval_$run.log 2>/dev/null && continue
  ( . $R/env7.sh; $P - $run <<'PY'
import sys; sys.path.insert(0, "scripts")
import train_listen as TL
run = TL.CK / sys.argv[1]
dev = TL.device(); get = TL._model_loader(run, dev)
for g in TL.dev_items(with_gz=True):
    for it in g:
        TL.cached_probs(get, run.name, "dev", it, dev)
print("probs done", run.name)
PY
  ) > $R/eval_$run.log 2>&1 || exit 1
  ( . $R/env8.sh
    $P scripts/listen_eval_v2.py --split dev --dets $run@f1 --refs raw --out $E/dev_audit8_fix0_$run >> $R/eval_$run.log 2>&1 && \
    $P scripts/bandmix.py sweep --runs $run=models/listening/$run --out outputs/cache/bandmix/sweep_$run.json >> $R/eval_$run.log 2>&1 && \
    echo EVALDONE >> $R/eval_$run.log ) || exit 1
done
echo BASEDONE >> $R/mix_chains.done
