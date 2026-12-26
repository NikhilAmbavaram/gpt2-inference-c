#!/usr/bin/env bash
# Day 6: test run_softmax on four sizes against NumPy.
# Run from the project folder with the venv active:   bash tools/check_softmax.sh
set -e
make debug
for size in "1 1" "3 5" "64 64" "4 50257"; do
    echo "=== softmax $size"
    python tools/make_case.py softmax $size --seed 0
    ./build/run_softmax_debug data/softmax_x.bin data/softmax_out.bin
    python tools/compare.py data/softmax_out.bin data/softmax_ref.npy
done
echo "All four sizes passed."
