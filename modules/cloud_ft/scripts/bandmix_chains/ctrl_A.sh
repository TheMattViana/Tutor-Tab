#!/bin/sh
# replaces chain A's driver: wait for the running mix25-s0 training, separate originals (one slot), then the mix25 chain
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
while kill -0 44563 2>/dev/null; do sleep 30; done
grep -q SEPDONE $R/separate.log 2>/dev/null || /Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python scripts/bandmix_separate.py --per-side 35 >> $R/separate.log 2>&1
CHAIN="r6_cleanAB_mix25:0 r6_cleanAB_mix25:1" sh $R/mix_chain.sh > $R/mix_chain_A2.log 2>&1
