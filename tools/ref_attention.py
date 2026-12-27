"""NumPy reference for GPT-2's causal multi-head self-attention (float64).

Day 11 answer key for the C version on Day 13.
Run from the project folder with the venv active:   python tools/ref_attention.py
"""

import sys

import numpy as np


def causal_self_attention(x, w_attn, b_attn, w_proj, b_proj, n_head, return_parts=False):
    """x [T, C], w_attn [C, 3C], b_attn [3C], w_proj [C, C], b_proj [C]. Returns [T, C].
    If return_parts, also returns a dict of q, k, v, scores, weights, merged."""
    qkv = x @ w_attn + b_attn
    q, k, v = np.split(qkv, 3, axis=-1)

    T = q.shape[0]
    C = x.shape[1]
    head_dim = C // n_head

    q = q.reshape(T, n_head, head_dim).transpose(1, 0, 2)
    k = k.reshape(T, n_head, head_dim).transpose(1, 0, 2)
    v = v.reshape(T, n_head, head_dim).transpose(1, 0, 2)

    scores = (q @ k.transpose(0,2,1)) / np.sqrt(head_dim)

    future = np.triu(np.ones((T, T)), k=1).astype(bool)
    masked = np.where(future, -np.inf, scores)

    e = np.exp(masked - masked.max(axis=-1, keepdims=True))
    weights = e / e.sum(axis=-1, keepdims=True)

    out = weights @ v
    merged = out.transpose(1, 0, 2).reshape(T, C)
    out = merged @ w_proj + b_proj

    if return_parts:
        return out, {"q": q, "k": k, "v": v, "scores": scores, "weights": weights, "merged": merged}
    else:
        return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def report(name, ok, detail=""):
    print(f"{name}: {'OK' if ok else 'FAIL'}")
    if not ok and detail:
        print("   ", detail)
    return ok


def random_weights(rng, C):
    """GPT-2-shaped random weights, times 0.02 like the real ones' scale."""
    w_attn = 0.02 * rng.standard_normal((C, 3 * C))
    b_attn = 0.02 * rng.standard_normal(3 * C)
    w_proj = 0.02 * rng.standard_normal((C, C))
    b_proj = 0.02 * rng.standard_normal(C)
    return w_attn, b_attn, w_proj, b_proj


def test_day9_example():
    # Day 9's worked example: 3 tokens, width 2, one head.
    X = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)
    Wq = np.array([[1, 0], [0, 1]], dtype=np.float64)
    Wk = np.array([[0, 1], [1, 0]], dtype=np.float64)
    Wv = np.array([[1, 2], [3, 4]], dtype=np.float64)
    w_attn = np.hstack([Wq, Wk, Wv])      # [2, 6]: q, k, v side by side
    b_attn = np.zeros(6)
    w_proj = np.eye(2)                    # identity, so c_proj changes nothing
    b_proj = np.zeros(2)
    out = causal_self_attention(X, w_attn, b_attn, w_proj, b_proj, n_head=1)
    want = np.array([[1, 2], [1.660, 2.660], [3.007, 4.510]])
    ok = out.shape == (3, 2) and np.allclose(out, want, atol=1e-3)
    return report("day 9 example", ok, f"got {np.round(out, 3).tolist()}, want {want.tolist()}")


def test_one_token(rng):
    # With T = 1 a token can only attend to itself, so the result
    # must be its own v row, put through c_proj.
    C, n_head = 768, 12
    w_attn, b_attn, w_proj, b_proj = random_weights(rng, C)
    x = rng.standard_normal((1, C))
    out = causal_self_attention(x, w_attn, b_attn, w_proj, b_proj, n_head)
    v = (x @ w_attn + b_attn)[:, 2 * C:]  # the v third of qkv
    want = v @ w_proj + b_proj
    ok = out.shape == (1, C) and np.allclose(out, want)
    return report("one token", ok, f"max diff {np.abs(out - want).max():.3g}")


def test_no_peeking(rng):
    # Change only the last token. Tokens 0-6 can't see it, so their
    # outputs must not move. Token 7's output should change.
    C, n_head, T = 768, 12, 8
    w_attn, b_attn, w_proj, b_proj = random_weights(rng, C)
    x = rng.standard_normal((T, C))
    x2 = x.copy()
    x2[-1] = rng.standard_normal(C)
    a = causal_self_attention(x, w_attn, b_attn, w_proj, b_proj, n_head)
    b = causal_self_attention(x2, w_attn, b_attn, w_proj, b_proj, n_head)
    earlier_same = np.allclose(a[:-1], b[:-1])
    last_moved = not np.allclose(a[-1], b[-1])
    detail = ("tokens 0-6 changed: the mask leaks the future" if not earlier_same
              else "token 7 didn't change: the last token isn't being used")
    return report("no peeking", earlier_same and last_moved, detail)


def test_real_size(rng):
    # GPT-2 small's size: width 768, 12 heads, every T from 1 to 16.
    C, n_head = 768, 12
    w_attn, b_attn, w_proj, b_proj = random_weights(rng, C)
    for T in range(1, 17):
        x = rng.standard_normal((T, C))
        out = causal_self_attention(x, w_attn, b_attn, w_proj, b_proj, n_head)
        if out.shape != (T, C) or not np.all(np.isfinite(out)):
            return report("real size, T = 1..16", False, f"T = {T}: got shape {out.shape}")
    return report("real size, T = 1..16", True)


def test_parts(rng):
    # Extra: the in-between results you'll compare your C code against on Day 13.
    C, n_head, T = 768, 12, 5
    w_attn, b_attn, w_proj, b_proj = random_weights(rng, C)
    x = rng.standard_normal((T, C))
    out, p = causal_self_attention(x, w_attn, b_attn, w_proj, b_proj, n_head, return_parts=True)
    hs = C // n_head
    checks = {
        "shapes": (p["q"].shape == (n_head, T, hs) and p["scores"].shape == (n_head, T, T)
                   and p["weights"].shape == (n_head, T, T) and p["merged"].shape == (T, C)),
        "rows sum to 1": np.allclose(p["weights"].sum(axis=-1), 1.0),
        "future weights are 0": np.all(p["weights"][:, np.triu_indices(T, 1)[0], np.triu_indices(T, 1)[1]] == 0),
        "token 0 = its own v": np.allclose(p["merged"][0], p["v"][:, 0, :].reshape(C)),
        "out = merged @ w_proj + b_proj": np.allclose(out, p["merged"] @ w_proj + b_proj),
    }
    bad = [k for k, ok in checks.items() if not ok]
    return report("in-between results (extra)", not bad, "failed: " + ", ".join(bad))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    results = [
        test_day9_example(),
        test_one_token(rng),
        test_no_peeking(rng),
        test_real_size(rng),
        test_parts(rng),
    ]
    sys.exit(0 if all(results) else 1)
