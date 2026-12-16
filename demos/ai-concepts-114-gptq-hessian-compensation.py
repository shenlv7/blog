#!/usr/bin/env python3
"""Concept 114: GPTQ error compensation — 4-bit weight quantization, numpy only.

Synthetic linear layer: Y = X W^T, W is 128x256, quantized to 4-bit per-row
symmetric (15 levels). RTN rounds every weight independently. GPTQ rounds
column by column and pushes each rounding error into the still-unquantized
columns using H^{-1}, where H = X^T X / N is the calibration Hessian.

This is a numpy simulation of one linear layer, not a GPU measurement.
"""
import numpy as np

OUT_FEAT, IN_FEAT, N_CAL = 128, 256, 512
SEEDS = (7, 8, 9)


def make_data(rng, rho, n=N_CAL):
    if rho == 0:
        X = rng.standard_normal((n, IN_FEAT))
    else:
        X = np.empty((n, IN_FEAT))
        X[:, 0] = rng.standard_normal(n)
        s = np.sqrt(1.0 - rho ** 2)
        for j in range(1, IN_FEAT):
            X[:, j] = rho * X[:, j - 1] + s * rng.standard_normal(n)
    X -= X.mean(0, keepdims=True)
    X /= X.std(0, keepdims=True)
    return X


def make_weight(rng):
    return rng.standard_normal((OUT_FEAT, IN_FEAT)) / np.sqrt(IN_FEAT)


def quant_scales(W):
    return np.max(np.abs(W), axis=1, keepdims=True) / 7.0


def q_round(W, scales):
    return np.clip(np.round(W / scales), -7, 7) * scales


def rtn(W):
    return q_round(W, quant_scales(W))


def gptq(W, H, damp=0.01):
    """Sequential column quantization; error goes into remaining columns."""
    d = W.shape[1]
    scales = quant_scales(W)
    Hd = H + damp * np.mean(np.diag(H)) * np.eye(d)
    Hinv = np.linalg.inv(Hd)
    Wwork = W.copy()
    Q = np.empty_like(W)
    for i in range(d):
        w = Wwork[:, i]
        q = q_round(w[:, None], scales)[:, 0]
        Q[:, i] = q
        err = (w - q) / Hinv[i, i]
        if i + 1 < d:
            Wwork[:, i + 1:] -= err[:, None] * Hinv[i, i + 1:][None, :]
    return Q


def out_err(X, W, Wq):
    Y, Yq = X @ W.T, X @ Wq.T
    return float(np.sum((Yq - Y) ** 2) / np.sum(Y ** 2))


def w_err(W, Wq):
    return float(np.sum((Wq - W) ** 2) / np.sum(W ** 2))


def main():
    print(f"layer {OUT_FEAT}x{IN_FEAT}, calibration rows {N_CAL}, 4-bit per-row\n")

    print("[1] input correlation vs GPTQ benefit (mean of 3 seeds)")
    for rho in (0.0, 0.5, 0.9, 0.95, 0.99):
        ratios, rtns, gptqs, conds = [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            X, W = make_data(rng, rho), make_weight(rng)
            H = X.T @ X / X.shape[0]
            rt, gp = out_err(X, W, rtn(W)), out_err(X, W, gptq(W, H, 0.01))
            ratios.append(gp / rt); rtns.append(rt); gptqs.append(gp)
            conds.append(np.linalg.cond(H))
        print(f"  rho={rho:<4} cond(H)={np.mean(conds):>9.0f}  "
              f"RTN={np.mean(rtns):.4e}  GPTQ={np.mean(gptqs):.4e}  "
              f"ratio={np.mean(ratios):.3f}")

    print("\n[2] same 4-bit, weight error vs output error (rho=0.95, seed=7)")
    rng = np.random.default_rng(7)
    X, W = make_data(rng, 0.95), make_weight(rng)
    H = X.T @ X / X.shape[0]
    for name, Wq in (("RTN", rtn(W)), ("GPTQ", gptq(W, H, 0.01))):
        print(f"  {name:<4} weight_MSE={w_err(W, Wq):.4e}  "
              f"output_MSE={out_err(X, W, Wq):.4e}")

    print("\n[3] H = I control (no off-diagonal curvature)")
    q = gptq(W, np.eye(IN_FEAT), 0.01)
    print(f"  GPTQ/RTN output error ratio = {out_err(X, W, q)/out_err(X, W, rtn(W)):.3f}")

    print("\n[4] fewer calibration rows than inputs (n=96, rho=0.95): damping")
    rng = np.random.default_rng(7)
    X96 = make_data(rng, 0.95, n=96)
    W96 = make_weight(np.random.default_rng(8))
    H96 = X96.T @ X96 / X96.shape[0]
    base = out_err(X96, W96, rtn(W96))
    print(f"  cond(H)={np.linalg.cond(H96):.2e}  RTN={base:.4e}")
    for damp in (0.0, 1e-8, 1e-4, 1e-2, 1e-1, 1.0):
        e = out_err(X96, W96, gptq(W96, H96, damp))
        print(f"  damp={damp:<6g} err={e:.4e}  ratio_vs_RTN={e/base:>8.3f}")


if __name__ == "__main__":
    main()
