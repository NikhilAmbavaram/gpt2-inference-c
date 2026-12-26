#!/usr/bin/env bash
# Day 8: test run_gelu on three sizes against NumPy.
# 196608 = 64 tokens x 3072, the width of GPT-2's MLP.
# Run from the project folder with the venv active:   bash tools/check_gelu.sh
set -e
make debug
for n in 1 1000 196608; do
    echo "=== gelu $n"
    python tools/make_case.py gelu $n --seed 0
    ./build/run_gelu_debug data/gelu_x.bin data/gelu_out.bin
    python tools/compare.py data/gelu_out.bin data/gelu_ref.npy
done
echo "All three sizes passed."
