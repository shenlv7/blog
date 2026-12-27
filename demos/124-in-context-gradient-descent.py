#!/usr/bin/env python3
"""124 上下文学习 = 隐式梯度下降（纯 numpy，无 GPU）

A. 构造性等价：一层线性自注意力（LSA）取 W_Q=W_K=P（只取 x）、W_V=(eta/n)e_y
   → 输出与「从 w=0 对 MSE 走一步 GD」逐位相同；两层残差 LSA → 两步 GD。
B. 训练：随机初始化 W_Q/W_K/W_V，Adam 在 ICL 线性回归任务上学 8000 步，
   看它学到的是「一步 GD」还是「最小二乘 / 岭回归」，并反读学到的矩阵结构。
C. 对照：零预测 / 一步 GD(最优 eta) / OLS(min-norm) / 岭回归。
"""
import numpy as np


def sample_tasks(rng, B, n, d):
    """w~N(0,I_d), x_i~N(0,I_d), y_i=x_i·w；返回 X, y, x_q, y_q。"""
    w = rng.normal(size=(B, d))
    X = rng.normal(size=(B, n, d))
    y = np.einsum('bnd,bd->bn', X, w)
    xq = rng.normal(size=(B, d))
    yq = np.einsum('bd,bd->b', xq, w)
    return X, y, xq, yq


def tokens(X, y, xq):
    """上下文 token = [x_i, y_i]；query token = [x_q, 0]（初始预测 0）。"""
    B, n, d = X.shape
    Zc = np.concatenate([X, y[..., None]], axis=-1)
    Zq = np.concatenate([xq, np.zeros((B, 1))], axis=-1)
    return np.concatenate([Zc, Zq[:, None, :]], axis=1)


def lsa_forward(Z, WQ, WK, WV, mask):
    Q = Z @ WQ
    K = Z @ WK
    V = (Z @ WV)[..., 0]                 # WV: (m,1) → 每个 token 的标量 value
    S = np.einsum('bnm,bkm->bnk', Q, K) * mask
    O = np.einsum('bnk,bk->bn', S, V)
    return O[:, -1], (Z, Q, K, V, S, O)


def lsa_backward(d_out, cache, mask):
    Z, Q, K, V, S, O = cache
    B, N, m = Z.shape
    dO = np.zeros((B, N)); dO[:, -1] = d_out
    dV = np.einsum('bnk,bn->bk', S, dO)
    dS = np.einsum('bn,bk->bnk', dO, V) * mask
    dQ = np.einsum('bnk,bkm->bnm', dS, K)
    dK = np.einsum('bnk,bnm->bkm', dS, Q)
    dWQ = np.einsum('bnk,bnm->km', Z, dQ)
    dWK = np.einsum('bnk,bnm->km', Z, dK)
    dWV = np.einsum('bnm,bn->m', Z, dV)[:, None]
    return dWQ, dWK, dWV


def train_lsa(n, d, steps=8000, B=64, lr=3e-3, seed=7, cache='124-weights.npz'):
    key_w = f'n{n}_d{d}'
    if cache and __import__('os').path.exists(cache):
        z = np.load(cache)
        if key_w + '_WQ' in z:
            print(f'  [cache] {key_w} 直接读 {cache}')
            return z[key_w + '_WQ'], z[key_w + '_WK'], z[key_w + '_WV']
    rng_t = np.random.default_rng(seed)
    m = d + 1
    WQ = rng_t.normal(scale=0.1 / np.sqrt(m), size=(m, m))
    WK = rng_t.normal(scale=0.1 / np.sqrt(m), size=(m, m))
    WV = rng_t.normal(scale=0.1 / np.sqrt(m), size=(m, 1))
    N = n + 1
    mask = np.tril(np.ones((N, N)))
    params = [WQ, WK, WV]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        lr_t = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t / steps)))
        X, y, xq, yq = sample_tasks(rng_t, B, n, d)
        Z = tokens(X, y, xq)
        out, fwd_cache = lsa_forward(Z, WQ, WK, WV, mask)
        loss = np.mean((out - yq) ** 2)
        d_out = 2 * (out - yq) / B
        grads = lsa_backward(d_out, fwd_cache, mask)
        for i, (p, g) in enumerate(zip(params, grads)):
            m1[i] = b1 * m1[i] + (1 - b1) * g
            m2[i] = b2 * m2[i] + (1 - b2) * g * g
            p -= lr_t * (m1[i] / (1 - b1 ** t)) / (np.sqrt(m2[i] / (1 - b2 ** t)) + eps)
        if t % 2000 == 0:
            print(f'  [d={d} n={n}] step {t:5d}  lr={lr_t:.1e}  train MSE {loss:.4f}')
    if cache:
        store = {}
        if __import__('os').path.exists(cache):
            store = {k: v for k, v in np.load(cache).items()}
        store[key_w + '_WQ'], store[key_w + '_WK'], store[key_w + '_WV'] = WQ, WK, WV
        np.savez(cache, **store)
    return WQ, WK, WV


def pred_lsa(Z, WQ, WK, WV):
    N = Z.shape[1]
    return lsa_forward(Z, WQ, WK, WV, np.tril(np.ones((N, N))))[0]


def pred_gd(X, y, xq, eta):
    """从 w0=0 走一步 GD：w1 = (eta/n)Xᵀy。"""
    w1 = eta * np.einsum('bnd,bn->bd', X, y) / X.shape[1]
    return np.einsum('bd,bd->b', xq, w1)


def pred_ols(X, y, xq):
    out = np.empty(len(X))
    for b in range(len(X)):
        w, *_ = np.linalg.lstsq(X[b], y[b], rcond=None)   # λ=0 → 最小范数 OLS
        out[b] = xq[b] @ w
    return out


def pred_ridge(X, y, xq, lam):
    out = np.empty(len(X))
    d = X.shape[-1]
    for b in range(len(X)):
        XtX = X[b].T @ X[b] + lam * np.eye(d)
        w = np.linalg.solve(XtX, X[b].T @ y[b])
        out[b] = xq[b] @ w
    return out


def layer_step(Z, eta):
    """残差 LSA 一层（构造版）：上下文 token 的 y 减去 Δy_j = (eta/n)Σ_k (x_j·x_k) y_k。

    Z 的最后一行是 query：它的 y 单独更新为 -(eta/n)Σ_k (x_q·x_k) y_k，
    且 query 不参与任何求和（否则它的 0 会把别的 token 拉偏）。"""
    X, y = Z[..., :-1], Z[..., -1]
    Xc, yc = X[:, :-1, :], y[:, :-1]
    Xq, yq = X[:, -1, :], y[:, -1]
    n_ctx = Xc.shape[1]
    Gc = np.einsum('bjd,bkd->bjk', Xc, Xc) / n_ctx
    dyc = -eta * np.einsum('bjk,bk->bj', Gc, yc)
    dyq = -eta * np.einsum('bd,bkd,bk->b', Xq, Xc, yc) / n_ctx
    y_new = np.concatenate([yc + dyc, (yq + dyq)[:, None]], axis=1)
    return np.concatenate([X, y_new[..., None]], axis=-1)


if __name__ == '__main__':
    # ================= A. 构造：一层 = 一步 GD，两层 = 两步 GD =================
    d, n, eta = 8, 20, 0.7
    P = np.zeros((d + 1, d + 1)); P[:d, :d] = np.eye(d)
    WV_gd = np.zeros((d + 1, 1)); WV_gd[-1, 0] = eta / n
    B = 256
    X, y, xq, yq = sample_tasks(np.random.default_rng(1), B, n, d)
    Z = tokens(X, y, xq)
    out1 = pred_lsa(Z, P, P, WV_gd)
    gd1 = pred_gd(X, y, xq, eta)
    e1 = np.abs(out1 - gd1)
    print('== A1 一层 LSA vs 一步 GD（W_Q=W_K=P, W_V=(eta/n)e_y, d=8 n=20 eta=0.7） ==')
    print(f'  {B} 个任务：最大误差 {e1.max():.3e}，平均 {e1.mean():.3e}，'
          f'相对 {e1.max()/np.abs(gd1).max():.3e}')
    WV_bad = np.zeros((d + 1, 1)); WV_bad[-1, 0] = eta     # 忘掉 1/n
    out_bad = pred_lsa(Z, P, P, WV_bad)
    print(f'  忘掉 1/n 缩放：相对误差 {np.abs(out_bad-gd1).max()/np.abs(gd1).max():.1f}×，'
          f'中位比值 {np.median(out_bad/gd1):.1f}')

    # 两步 GD：w2 = w1 + (eta/n)Xᵀ(y - Xw1)
    w1 = eta * np.einsum('bnd,bn->bd', X, y) / n
    w2 = w1 + eta * np.einsum('bnd,bn->bd', X, y - np.einsum('bnd,bd->bn', X, w1)) / n
    gd2 = np.einsum('bd,bd->b', xq, w2)
    Z1 = layer_step(Z, eta)                       # 第 1 层：上下文 token 的 y 减去 Δy
    Z2 = layer_step(Z1, eta)                      # 第 2 层：对残差再做一次
    out2 = -Z2[:, -1, -1]                         # 残差更新：query 的 y = -(x_q·w2)
    e2 = np.abs(out2 - gd2)
    print(f'== A2 两层残差 LSA vs 两步 GD：最大误差 {e2.max():.3e}，相对 {e2.max()/np.abs(gd2).max():.3e} ==')

    # ================= B. 闭式锚点：一步 GD 的最优学习率 =================
    # 预测 = x_q·(eta*Â w)，Â = XᵀX/n。E_w‖etaÂw − w‖² = eta²E[tr Â²] − 2eta E[tr Â] + d
    # 最优 eta* = E[tr Â] / E[tr Â²]，MSE* = d − (E tr Â)² / (E tr Â²)
    print('\n== B 闭式锚点：一步 GD 的最优学习率（d=16，4000 个任务求期望） ==')
    anchors = {}
    rng_a = np.random.default_rng(5)
    for n_ in (8, 16, 32):
        Xa = rng_a.normal(size=(4000, n_, 16))
        A = np.einsum('bnd,bne->bde', Xa, Xa) / n_
        trA = np.trace(A, axis1=1, axis2=2)
        trA2 = np.einsum('bde,bde->b', A, A)
        eta_s = trA.mean() / trA2.mean()
        mse_s = 16 - trA.mean() ** 2 / trA2.mean()
        anchors[n_] = (eta_s, mse_s)
        print(f'  n={n_:2d}: E[trÂ]={trA.mean():.2f}, E[trÂ²]={trA2.mean():.1f} → '
              f'eta*={eta_s:.3f}, MSE*={mse_s:.3f}')

    # ================= C. 训练：它自己会学成什么样 =================
    print('\n== C 训练 1 层 LSA（Adam, 8000 步, batch 64, 余弦降 lr, d=16） ==')
    rows = []
    for n_ in (8, 16, 32):
        WQ, WK, WV = train_lsa(n_, 16, steps=8000, B=64, lr=3e-3)
        rng_v = np.random.default_rng(99)
        Xv, yv, xqv, yqv = sample_tasks(rng_v, 2048, n_, 16)
        Zv = tokens(Xv, yv, xqv)
        p_lsa = pred_lsa(Zv, WQ, WK, WV)
        eta_s = anchors[n_][0]
        p_gd = pred_gd(Xv, yv, xqv, eta_s)
        mse_gd = float(np.mean((p_gd - yqv) ** 2))
        p_gd1 = pred_gd(Xv, yv, xqv, 1.0)
        eta_eff = float(p_gd1 @ p_lsa / (p_gd1 @ p_gd1))
        cos_sim = float(p_lsa @ p_gd / (np.linalg.norm(p_lsa) * np.linalg.norm(p_gd)))
        p_ols = pred_ols(Xv, yv, xqv)
        ridge = min((np.mean((pred_ridge(Xv, yv, xqv, l) - yqv) ** 2), l)
                    for l in [1e-6, 1e-3, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0])
        wv_x = np.linalg.norm(WV[:16]); wv_y = abs(WV[-1, 0])
        rows.append(dict(n=n_, zero=np.mean(yqv ** 2), lsa=np.mean((p_lsa - yqv) ** 2),
                         gd=mse_gd, eta_star=eta_s, eta_eff=eta_eff, cos=cos_sim,
                         ols=np.mean((p_ols - yqv) ** 2), ridge=ridge[0], ridge_l=ridge[1],
                         wv_x=wv_x, wv_y=wv_y))
        r = rows[-1]
        print(f'  n={n_:2d}: LSA {r["lsa"]:7.3f} | GD1(η*) {mse_gd:7.3f} | 比值 {r["lsa"]/mse_gd:.3f}'
              f' | OLS {r["ols"]:.4f} | 零 {r["zero"]:.2f}'
              f' | eta_eff {eta_eff:.3f} vs eta* {eta_s:.3f}'
              f' | cos(LSA,GD) {cos_sim:.4f}'
              f' | WV: x {wv_x:.4f} / y {wv_y:.4f}')

    print('\n== D 表：测试 MSE（2048 任务, d=16；η* 取 B 的闭式值） ==')
    print('   n | 零预测 | 一步 GD(η*) | 1层 LSA | LSA/GD | OLS  | 岭(λ*)        | eta_eff | η*    | cos')
    for r in rows:
        print(f'  {r["n"]:2d} | {r["zero"]:6.2f} | {r["gd"]:11.3f} | {r["lsa"]:7.3f} '
              f'| {r["lsa"]/r["gd"]:6.3f} | {r["ols"]:4.3f} | {r["ridge"]:5.3f}({r["ridge_l"]:<5g})'
              f' | {r["eta_eff"]:7.3f} | {r["eta_star"]:.3f} | {r["cos"]:.4f}')
