# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare per-row log-probability dumps by KL divergence and top-1 agreement."""

import sys

import numpy as np

O = sys.argv[1].rstrip("/") + "/"
V = 151936
a = {
    k: np.memmap(O + f"lp_{k}.bin", dtype=np.float32, mode="r").reshape(-1, V)
    for k in ("off", "prof", "off2", "allqmv", "dqonly")
}


def cmp(x, y):
    X, Y = a[x], a[y]
    kl = []
    top = 0
    maxd = 0
    n = X.shape[0]
    eq = 0
    for i in range(0, n, 200):
        p = X[i : i + 200].astype(np.float64)
        q = Y[i : i + 200].astype(np.float64)
        kl.append((np.exp(p) * (p - q)).sum(1))
        top += (p.argmax(1) == q.argmax(1)).sum()
        maxd = max(maxd, np.abs(p - q).max())
        eq += sum(np.array_equal(p[j], q[j]) for j in range(len(p)))
    kl = np.concatenate(kl)
    print(
        f"{x} vs {y}: rows={n} KL mean={kl.mean():.3e} median={np.median(kl):.3e} p99={np.quantile(kl, 0.99):.3e} max={kl.max():.3e} top1={top / n * 100:.2f}% ({n - top} flips) bitwise_rows={eq}"
    )


cmp("off", "allqmv")
cmp("off", "dqonly")
cmp("off", "prof")
