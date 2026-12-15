#!/bin/sh
# MUSDB18-HQ (research-only) report-only dev set v2: runs in the first slot freed by a big seed-0 run
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs; M=/Users/mmv5513/Documents/GitHub/gta-features/data/external/musdb18hq
while ! grep -q "RUNDONE r6_cleanAB_big" $R/mix_chains.done 2>/dev/null; do sleep 60; done
[ -d "$M/test" ] && [ -f $R/musdb_unzip.ok ] || { (cd $M && unzip -q -o musdb18hq.zip -x "*/mixture.wav" "*/other.wav") && touch $R/musdb_unzip.ok; } || exit 1
( . $R/env8.sh; export BANDMIX_SET=v2
  $P scripts/bandmix.py musdb-root && $P scripts/bandmix.py prep && $P scripts/bandmix.py build && \
  $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
  $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2,r6_cleanAB_mix25-s0=models/listening/r6_cleanAB_mix25-s0,r6_cleanAB_mix50-s0=models/listening/r6_cleanAB_mix50-s0 && \
  $P scripts/bandmix.py table ) > $R/v2_build.log 2>&1 && echo V2DONE >> $R/mix_chains.done
