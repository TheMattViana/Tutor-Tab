#!/bin/sh
# slot B: after v3: mix50-s0 re-tune (extended grid) + eval + v3 sweep -> syn30v3 s0-2 v1+v3 sweeps -> big50-s0 -> MUSDB v2 (report-only)
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; M=/Users/mmv5513/Documents/GitHub/gta-features/data/external/musdb18hq
while ! grep -q V3DONE $R/mix_chains.done 2>/dev/null; do sleep 30; done
CHAIN="r6_cleanAB_mix50:0" sh $R/mix_chain2.sh > $R/mix_chain_B2.log 2>&1
for k in 0 1 2; do r=r6_cleanAB_syn30v3-s$k; [ -f outputs/cache/bandmix/sweep3_$r.json ] && continue; ( . $R/env8.sh; $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep_$r.json && BANDMIX_SET=v3 $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep3_$r.json ) > $R/sweep_$r.log 2>&1; done
CHAIN="r6_cleanAB_big50:0" sh $R/mix_chain2.sh > $R/mix_chain_B3.log 2>&1
[ -f $R/musdb_unzip.ok ] || { (cd $M && unzip -q -o musdb18hq.zip -x "*/mixture.wav" "*/other.wav") && touch $R/musdb_unzip.ok; } || exit 1
( . $R/env8.sh; export BANDMIX_SET=v2
  $P scripts/bandmix.py musdb-root && $P scripts/bandmix.py prep && $P scripts/bandmix.py build && \
  $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
  $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2,r6_cleanAB_mix25-s0=models/listening/r6_cleanAB_mix25-s0,r6_cleanAB_mix50-s0=models/listening/r6_cleanAB_mix50-s0,r6_cleanAB_big25-s0=models/listening/r6_cleanAB_big25-s0,r6_cleanAB_big50-s0=models/listening/r6_cleanAB_big50-s0 && \
  $P scripts/bandmix.py table ) > $R/v2_build.log 2>&1 && echo V2DONE >> $R/mix_chains.done
