#!/usr/bin/env bash
# Day 7: test run_layernorm on four sizes against NumPy.
# Run from the project folder with the venv active:   bash tools/check_layernorm.sh
set -e
make debug
for size in "1 1" "3 5" "64 768" "1024 768"; do
    echo "=== layernorm $size"
    python tools/make_case.py layernorm $size --seed 0
    ./build/run_layernorm_debug data/layernorm_x.bin data/layernorm_gamma.bin data/layernorm_beta.bin data/layernorm_out.bin
    python tools/compare.py data/layernorm_out.bin data/layernorm_ref.npy
done
echo "All four sizes passed."
