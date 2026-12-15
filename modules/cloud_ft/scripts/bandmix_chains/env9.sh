# label round v3 (gta-data c594735: v3 offsets, v3 grades): train and score on one ruler; own probs/notes caches (_lab3)
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 LISTEN_ITEMS=items_r7 LISTEN_SPLIT=v2 PYTHONPATH=src
export LISTEN_SNAPSHOT=outputs/cache/listening/snap_c594735 LISTEN_LABEL_FIX=outputs/cache/listening/label_fix_r4b.csv
export LISTEN_READER_SHIFT=1 LISTEN_EVAL_IDS=outputs/cache/listening/r4b_ids.json LISTEN_USABLE_STRICT=1
export LISTEN_TIME_FIX=outputs/cache/listening/time_fix_r9.json LISTEN_SCORE_OFFSET=fixed LISTEN_CACHE_TAG=lab3
export LISTEN_SYNTH_DIR=/Users/mmv5513/Documents/GitHub/gta-synth/outputs/cache/synth
P=/Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python
cd /Users/mmv5513/Documents/GitHub/gta-mix
