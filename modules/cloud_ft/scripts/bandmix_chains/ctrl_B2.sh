#!/bin/sh
# slot B: wait mix50-s0 training -> mix50-s0 tune/eval (v3 sweep waits for V3DONE) -> big50-s0
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
while kill -0 69673 2>/dev/null; do sleep 30; done
CHAIN="r6_cleanAB_mix50:0" sh $R/mix_chain2.sh > $R/mix_chain_B2.log 2>&1
while ! grep -q V3DONE $R/mix_chains.done 2>/dev/null; do sleep 60; done
CHAIN="r6_cleanAB_big50:0" sh $R/mix_chain2.sh > $R/mix_chain_B3.log 2>&1
