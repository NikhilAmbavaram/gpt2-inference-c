#!/usr/bin/env bash
# Day 4, Step F: test run_matmul on four sizes against NumPy.
# Run from the project folder with the venv active:   bash tools/check_matmul.sh
set -e
make debug
for size in "1 1 1" "2 5 3" "64 768 2304" "64 3072 768"; do
    echo "=== matmul $size"
    python tools/make_case.py matmul $size --seed 0
    ./build/run_matmul_debug data/matmul_A.bin data/matmul_B.bin data/matmul_out.bin
    python tools/compare.py data/matmul_out.bin data/matmul_ref.npy
done
echo "All four sizes passed."
