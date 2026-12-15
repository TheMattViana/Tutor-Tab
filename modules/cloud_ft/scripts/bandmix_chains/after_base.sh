#!/bin/sh
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; E=outputs/cache/listening/eval_v2
while ! grep -q BASEDONE $R/mix_chains.done 2>/dev/null; do sleep 30; done
( . $R/env8.sh; $P scripts/listen_eval_v2.py --split dev --dets r6_cleanAB-s1@f1 --refs raw --out $E/dev_audit8_fix0_r6_cleanAB-s1 > $R/eval_s1_redo.log 2>&1 && echo EVALDONE >> $R/eval_s1_redo.log )
CHAIN="r6_cleanAB_mix50:0 r6_cleanAB_mix50:1" sh $R/mix_chain.sh > $R/mix_chain_B.log 2>&1
