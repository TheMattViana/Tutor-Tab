#!/bin/sh
# slot A: wait mix25-s0 training -> separation -> prep + build v3 -> v3 baselines -> mix25-s0 tune/eval -> big25-s0
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
while kill -0 44563 2>/dev/null; do sleep 30; done
grep -q SEPDONE $R/separate.log 2>/dev/null || /Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python scripts/bandmix_separate.py --per-side 35 >> $R/separate.log 2>&1
grep -q SEPDONE $R/separate.log || exit 1
if ! grep -q V3DONE $R/mix_chains.done 2>/dev/null; then
  ( . $R/env8.sh; export BANDMIX_SET=v3
    $P scripts/bandmix.py prep && $P scripts/bandmix.py build && \
    $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
    $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2 && \
    $P scripts/bandmix.py table ) > $R/v3_build.log 2>&1 && echo V3DONE >> $R/mix_chains.done
fi
grep -q V3DONE $R/mix_chains.done || exit 1
CHAIN="r6_cleanAB_mix25:0 r6_cleanAB_big25:0" sh $R/mix_chain2.sh > $R/mix_chain_A3.log 2>&1
