#!/usr/bin/env bash
# Day 13: test run_attention against your Day 11 NumPy reference.
# Sizes are "T C n_head". The 1-head runs come first: if those fail, the bug is
# inside the per-head math; if only the 12-head runs fail, it's the head offsets.
# Run from the project folder with the venv active:   bash tools/check_attention.sh
set -e
make debug
for size in "1 64 1" "16 64 1" "1 768 12" "16 768 12" "64 768 12"; do
    set -- $size
    echo "=== attention T=$1 C=$2 n_head=$3"
    python tools/make_case.py attention $size --seed 0
    ./build/run_attention_debug data/attention_qkv.bin data/attention_out.bin $3
    python tools/compare.py data/attention_out.bin data/attention_ref.npy
done
echo "All five sizes passed."
