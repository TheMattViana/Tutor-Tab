#!/bin/sh
# slot B (idle while mix50 waits for v3): separation of originals -> prep + build v3 -> v3 baselines
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
grep -q SEPDONE $R/separate.log 2>/dev/null || /Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python scripts/bandmix_separate.py --per-side 35 >> $R/separate.log 2>&1
grep -q SEPDONE $R/separate.log || exit 1
( . $R/env8.sh; export BANDMIX_SET=v3
  $P scripts/bandmix.py prep && $P scripts/bandmix.py build && \
  $P scripts/bandmix.py score --dets basic_pitch,r2-s0,r5-s0,r6@0.93,r6@0.90 && \
  $P scripts/bandmix.py sweep --runs r2-s0,r5-s0,r6_cleanAB-s0=models/listening/r6_cleanAB-s0,r6_cleanAB-s1=models/listening/r6_cleanAB-s1,r6_cleanAB-s2=models/listening/r6_cleanAB-s2 && \
  $P scripts/bandmix.py table ) > $R/v3_build.log 2>&1 && echo V3DONE >> $R/mix_chains.done
