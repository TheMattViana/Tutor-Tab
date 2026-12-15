#!/bin/sh
# slot A: wait mix25-s0 training -> mix25-s0 tune/eval (+ v3 sweep after V3DONE) -> big25-s0
cd /Users/mmv5513/Documents/GitHub/gta-mix
R=outputs/cache/runlogs
while kill -0 44563 2>/dev/null; do sleep 30; done
CHAIN="r6_cleanAB_mix25:0" sh $R/mix_chain2.sh > $R/mix_chain_A3.log 2>&1
CHAIN="r6_cleanAB_big25:0" sh $R/mix_chain2.sh > $R/mix_chain_A4.log 2>&1
