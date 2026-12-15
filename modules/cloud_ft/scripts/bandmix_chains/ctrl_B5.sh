#!/bin/sh
# slot B: (syn30v3-s0 sweeps, already running) -> MUSDB test stems + bandmix_dev_v2 -> separation front end on v2 and v3
#   -> syn30v3 s1/s2 sweeps -> big50-s0 -> v2 report-only score / sweeps / table
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; Z=/Users/mmv5513/Documents/GitHub/gta-features/data/external/musdb18hq/musdb18hq.zip; D=outputs/cache/bandmix/musdb18hq
while kill -0 45832 2>/dev/null; do sleep 30; done
[ -f $R/musdb_unzip.ok ] || { mkdir -p $D && unzip -q -o $Z "test/*/drums.wav" "test/*/bass.wav" "test/*/vocals.wav" -d $D && touch $R/musdb_unzip.ok; } || exit 1
RS=r2-s0,r6,r6_cleanAB_syn30v3-s0=models/listening/r6_cleanAB_syn30v3-s0,r6_cleanAB_mix50-s0=models/listening/r6_cleanAB_mix50-s0
if ! grep -q SEPFDONE $R/mix_chains.done; then
( . $R/env8.sh
  [ -f data/bandmix/bandmix_dev_v2.json ] || { BANDMIX_SET=v2 $P scripts/bandmix.py musdb-root && BANDMIX_SET=v2 $P scripts/bandmix.py prep && \
      BANDMIX_SET=v2 $P scripts/bandmix.py build; } > $R/v2_build.log 2>&1 || exit 1
  BANDMIX_SET=v2 $P scripts/bandmix.py sepfront > $R/sepfront_v2.log 2>&1 && \
  BANDMIX_SET=v3 $P scripts/bandmix.py sepfront > $R/sepfront_v3.log 2>&1 && \
  BANDMIX_SET=v2 $P scripts/bandmix.py septable --runs $RS > $R/septable_v2.log 2>&1 && \
  BANDMIX_SET=v3 $P scripts/bandmix.py septable --runs $RS > $R/septable_v3.log 2>&1 ) && echo SEPFDONE >> $R/mix_chains.done || exit 1
fi
for k in 1 2; do r=r6_cleanAB_syn30v3-s$k; [ -f outputs/cache/bandmix/sweep3_$r.json ] && continue; ( . $R/env8.sh; $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep_$r.json && BANDMIX_SET=v3 $P scripts/bandmix.py sweep --runs $r=models/listening/$r --out outputs/cache/bandmix/sweep3_$r.json ) > $R/sweep_$r.log 2>&1; done
CHAIN="r6_cleanAB_big50:0" sh $R/mix_chain2.sh > $R/mix_chain_B3.log 2>&1
( . $R/env8.sh; export BANDMIX_SET=v2
  $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
  $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2,r6_cleanAB_syn30v3-s0=models/listening/r6_cleanAB_syn30v3-s0,r6_cleanAB_syn30v3-s1=models/listening/r6_cleanAB_syn30v3-s1,r6_cleanAB_syn30v3-s2=models/listening/r6_cleanAB_syn30v3-s2,r6_cleanAB_mix25-s0=models/listening/r6_cleanAB_mix25-s0,r6_cleanAB_mix50-s0=models/listening/r6_cleanAB_mix50-s0,r6_cleanAB_big25-s0=models/listening/r6_cleanAB_big25-s0,r6_cleanAB_big50-s0=models/listening/r6_cleanAB_big50-s0 && \
  $P scripts/bandmix.py table ) > $R/v2_report.log 2>&1 && echo V2DONE >> $R/mix_chains.done
