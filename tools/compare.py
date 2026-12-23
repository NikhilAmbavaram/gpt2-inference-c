"""Compare the C program's output file with NumPy's reference answer.

Usage:
    python tools/compare.py OUT.bin REF.npy [--tol 1e-4]

Prints max abs error, the largest absolute value in the reference, and
normalized error = max abs error / largest reference value. Exits 0 and prints
PASS if normalized error < tol, otherwise prints FAIL and exits 1.

Why divide by the largest value: it works for every kernel, including softmax,
whose outputs are mostly near zero (dividing by the average size there would
make correct float32 results look wrong).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensorfile import load  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Compare C output with a NumPy reference.")
    p.add_argument("out")
    p.add_argument("ref")
    p.add_argument("--tol", type=float, default=1e-4)
    args = p.parse_args()

    try:
        out = load(args.out)
    except (OSError, ValueError) as e:
        print(f"FAIL: could not read {args.out}: {e}")
        sys.exit(1)
    ref = np.load(args.ref)

    if out.shape != ref.shape:
        print(f"FAIL: shape {list(out.shape)} from C, but the reference is {list(ref.shape)}")
        sys.exit(1)
    if not np.isfinite(out).all():
        bad = int((~np.isfinite(out)).sum())
        print(f"FAIL: {bad} value(s) are NaN or infinity")
        sys.exit(1)

    err = np.abs(out.astype(np.float64) - ref)
    max_abs = float(err.max())
    scale = float(np.abs(ref).max())
    norm = max_abs / scale if scale > 0 else max_abs
    worst = np.unravel_index(int(err.argmax()), err.shape)

    print(f"shape            {list(out.shape)}")
    print(f"max abs error    {max_abs:.2e}   (at index {list(map(int, worst))})")
    print(f"largest |ref|    {scale:.3g}")
    print(f"normalized error {norm:.2e}   (pass below {args.tol:g})")
    if norm < args.tol:
        print("PASS")
        sys.exit(0)
    print(f"FAIL   C gave {float(out[worst]):.6g}, reference is {float(ref[worst]):.6g}")
    sys.exit(1)


if __name__ == "__main__":
    main()
