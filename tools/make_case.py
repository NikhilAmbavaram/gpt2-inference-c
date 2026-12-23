"""Make random inputs plus NumPy's correct answer for one kernel test.

Usage (run from the project folder, inside the venv):
    python tools/make_case.py matmul M K N [--seed 0]
    python tools/make_case.py softmax R C [--seed 0]
    python tools/make_case.py layernorm R C [--seed 0]
    python tools/make_case.py gelu N [--seed 0]

Inputs go to data/<op>_*.bin in the tensor format. The correct answer goes to
data/<op>_ref.npy, computed in float64 from the exact float32 inputs the C code reads.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensorfile import save  # noqa: E402

DATA = "data"


def f64(a):
    return a.astype(np.float64)


def case_matmul(rng, M, K, N):
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    save(f"{DATA}/matmul_A.bin", A)
    save(f"{DATA}/matmul_B.bin", B)
    ref = f64(A) @ f64(B)
    return {"A": A.shape, "B": B.shape}, ref


def case_softmax(rng, R, C):
    x = (10.0 * rng.standard_normal((R, C))).astype(np.float32)  # times 10: some large values
    save(f"{DATA}/softmax_x.bin", x)
    xd = f64(x)
    e = np.exp(xd - xd.max(axis=1, keepdims=True))
    ref = e / e.sum(axis=1, keepdims=True)
    return {"x": x.shape}, ref


def case_layernorm(rng, R, C, eps=1e-5):
    x = rng.standard_normal((R, C)).astype(np.float32)
    gamma = (1.0 + 0.1 * rng.standard_normal(C)).astype(np.float32)
    beta = (0.1 * rng.standard_normal(C)).astype(np.float32)
    save(f"{DATA}/layernorm_x.bin", x)
    save(f"{DATA}/layernorm_gamma.bin", gamma)
    save(f"{DATA}/layernorm_beta.bin", beta)
    xd = f64(x)
    mu = xd.mean(axis=1, keepdims=True)
    var = ((xd - mu) ** 2).mean(axis=1, keepdims=True)  # divide by N, not N - 1
    ref = (xd - mu) / np.sqrt(var + eps) * f64(gamma) + f64(beta)
    return {"x": x.shape, "gamma": gamma.shape, "beta": beta.shape}, ref


def case_gelu(rng, N):
    x = rng.uniform(-6.0, 6.0, N).astype(np.float32)
    save(f"{DATA}/gelu_x.bin", x)
    xd = f64(x)
    ref = 0.5 * xd * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (xd + 0.044715 * xd**3)))  # tanh form, as GPT-2
    return {"x": x.shape}, ref


CASES = {
    "matmul": (case_matmul, ["M", "K", "N"]),
    "softmax": (case_softmax, ["R", "C"]),
    "layernorm": (case_layernorm, ["R", "C"]),
    "gelu": (case_gelu, ["N"]),
}


def main():
    p = argparse.ArgumentParser(description="Make a random test case and its reference answer.")
    p.add_argument("op", choices=sorted(CASES))
    p.add_argument("sizes", nargs="+", type=int)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    fn, names = CASES[args.op]
    if len(args.sizes) != len(names):
        p.error(f"{args.op} needs {len(names)} sizes: {' '.join(names)}")
    if any(s < 1 for s in args.sizes):
        p.error("every size must be at least 1")

    os.makedirs(DATA, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    inputs, ref = fn(rng, *args.sizes)
    np.save(f"{DATA}/{args.op}_ref.npy", ref)

    desc = ", ".join(f"{k} {list(v)}" for k, v in inputs.items())
    print(f"{args.op}: wrote {desc}, ref {list(ref.shape)}  (seed {args.seed})")


if __name__ == "__main__":
    main()
