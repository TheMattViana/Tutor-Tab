#!/bin/sh
# slot B: (separation front-end subshell 57933, running) -> SEPFDONE -> mix25-s1 (seed 0 beat the v3 bar) -> syn30v3 s1/s2
#   sweeps -> syn30v3_big25-s0 -> v2 report-only score / sweeps / table
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
while kill -0 57933 2>/dev/null; do sleep 30; done
[ -f results/bandmix-sepfront-v3.json ] && echo SEPFDONE >> $R/mix_chains.done
CHAIN="r6_cleanAB_mix25:1" sh $R/mix_chain2.sh > $R/mix_chain_B4.log 2>&1
for k in 1 2; do r=r6_cleanAB_syn30v3-s$k; [ -f outputs/cache/bandmix/sweep3_$r.json ] && continue; ( . $R/env8.sh; $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep_$r.json && BANDMIX_SET=v3 $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep3_$r.json ) > $R/sweep_$r.log 2>&1; done
CHAIN="r6_cleanAB_syn30v3_big25:0" sh $R/mix_chain2.sh > $R/mix_chain_B5.log 2>&1
( . $R/env8.sh; export BANDMIX_SET=v2
  $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
  $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2,r6_cleanAB_syn30v3-s0=models/listening/r6_cleanAB_syn30v3-s0,r6_cleanAB_syn30v3-s1=models/listening/r6_cleanAB_syn30v3-s1,r6_cleanAB_syn30v3-s2=models/listening/r6_cleanAB_syn30v3-s2,r6_cleanAB_mix25-s0=models/listening/r6_cleanAB_mix25-s0,r6_cleanAB_mix50-s0=models/listening/r6_cleanAB_mix50-s0,r6_cleanAB_big25-s0=models/listening/r6_cleanAB_big25-s0,r6_cleanAB_mix25-s1=models/listening/r6_cleanAB_mix25-s1 && \
  $P scripts/bandmix.py table ) > $R/v2_report.log 2>&1 && echo V2DONE >> $R/mix_chains.done
