import sys

import numpy as np

np.set_printoptions(precision=3, suppress=True)


def show(name, m):
    print(f"{name}:")
    print(m)
    print()


def attention(X, Wq, Wk, Wv):
    """Single-head causal self-attention, one step at a time.
    X is [T, d]: one row per token. Returns (weights, output)."""
    T, d = X.shape

    # Step 1: each token makes its query, key and value.
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    show("Q = X @ Wq", Q)
    show("K = X @ Wk", K)
    show("V = X @ Wv", V)

    # Step 2: scores. Entry (i, j) = query i . key j, divided by sqrt(d).
    # K.T turns keys into columns, so Q @ K.T does every dot product at once.
    scores = (Q @ K.T) / np.sqrt(d)
    show(f"scores = Q @ K.T / sqrt({d})", scores)

    # Step 3: mask the future. np.triu(..., k=1) is 1 above the diagonal
    # (every j > i) and 0 elsewhere; those positions become -inf.
    future = np.triu(np.ones((T, T)), k=1).astype(bool)
    masked = np.where(future, -np.inf, scores)
    show("masked scores", masked)

    # Step 4: softmax each row, with the max subtracted first (Day 6).
    # exp(-inf) is exactly 0, so masked tokens get no weight.
    e = np.exp(masked - masked.max(axis=1, keepdims=True))
    weights = e / e.sum(axis=1, keepdims=True)
    show("weights (softmax of each row)", weights)

    # Step 5: each output row is the weighted mix of the value rows.
    out = weights @ V
    show("output = weights @ V", out)

    return weights, out


def check(name, got, want):
    ok = np.allclose(got, want, atol=1e-3)
    print(f"{name:<10} {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("  got: ", got.round(3).tolist())
        print("  want:", want)
    return ok


def main():
    all_ok = True

    print("=" * 50)
    print("Worked example")
    print("=" * 50)
    X = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)
    Wq = np.array([[1, 0], [0, 1]], dtype=np.float64)
    Wk = np.array([[0, 1], [1, 0]], dtype=np.float64)
    Wv = np.array([[1, 2], [3, 4]], dtype=np.float64)
    w, out = attention(X, Wq, Wk, Wv)
    all_ok &= check("weights", w, [[1, 0, 0], [0.670, 0.330, 0], [0.248, 0.248, 0.503]])
    all_ok &= check("output", out, [[1, 2], [1.660, 2.660], [3.007, 4.510]])
    print()

    print("=" * 50)
    print("Your turn")
    print("=" * 50)
    X = np.array([[2, 1], [1, 3], [0, 1]], dtype=np.float64)
    Wq = np.array([[1, 0], [1, 1]], dtype=np.float64)
    Wk = np.array([[1, 1], [0, 1]], dtype=np.float64)
    Wv = np.array([[1, 0], [0, 2]], dtype=np.float64)
    w, out = attention(X, Wq, Wk, Wv)
    all_ok &= check("weights", w, [[1, 0, 0], [0.670, 0.330, 0], [0.486, 0.486, 0.029]])
    all_ok &= check("output", out, [[2, 2], [1.670, 3.321], [1.457, 3.943]])
    print()

    print("Both examples match." if all_ok else "Something doesn't match.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()