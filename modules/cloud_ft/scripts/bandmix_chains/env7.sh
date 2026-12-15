export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 LISTEN_ITEMS=items_r7 LISTEN_SPLIT=v2 PYTHONPATH=src
export LISTEN_SNAPSHOT=outputs/cache/listening/snap_39a16a6 LISTEN_LABEL_FIX=outputs/cache/listening/label_fix_r4b.csv
export LISTEN_READER_SHIFT=1 LISTEN_EVAL_IDS=outputs/cache/listening/r4b_ids.json LISTEN_USABLE_STRICT=1
export LISTEN_TIME_FIX=outputs/cache/listening/time_fix_r7.json
P=/Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python
cd /Users/mmv5513/Documents/GitHub/gta-mix
export LISTEN_SYNTH_DIR=/Users/mmv5513/Documents/GitHub/gta-synth/outputs/cache/synth
