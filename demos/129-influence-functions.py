#!/usr/bin/env python3
"""129 · 影响函数：哪条训练数据造成了这个错

纯 numpy（softmax 回归：凸目标，Hessian 可精确算；非 GPU 实测、非大模型实测）。
对照：闭式影响函数 I(z_i, z_test) = -g_test^T H^{-1} g_i  vs  n 次真·留一重训。
"""
import numpy as np
import time


def softmax(Z):
    Z = Z - Z.max(axis=-1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=-1, keepdims=True)


def feat(X):
    return np.hstack([X, np.ones((len(X), 1))])


def grad_single(x, y, W):
    p = softmax(x @ W)
    Y = np.zeros_like(p)
    Y[y] = 1.0
    return np.outer(x, p - Y)


def full_hessian(X, W, lam):
    n, d1 = X.shape
    K = W.shape[1]
    P = softmax(X @ W)
    D = d1
    H = np.zeros((D * K, D * K))
    for k in range(K):
        wk = P[:, k] * (1 - P[:, k])
        H[k * D:(k + 1) * D, k * D:(k + 1) * D] = X.T @ (X * wk[:, None]) / n
        for j in range(k + 1, K):
            wjk = -P[:, k] * P[:, j]
            B = X.T @ (X * wjk[:, None]) / n
            H[k * D:(k + 1) * D, j * D:(j + 1) * D] = B
            H[j * D:(j + 1) * D, k * D:(k + 1) * D] = B.T
    for k in range(K):
        H[k * D:k * D + d1, k * D:k * D + d1] += lam * np.eye(d1)
    return H


def train(X, y, lam, iters=30):
    n, d1 = X.shape
    K = y.max() + 1
    W = np.zeros((d1, K))
    Y = np.eye(K)[y]
    for _ in range(iters):
        P = softmax(X @ W)
        G = X.T @ (P - Y) / n + lam * np.vstack([W[:-1], np.zeros((1, K))])
        if np.abs(G).max() < 1e-10:
            break
        H = full_hessian(X, W, lam)
        step = np.linalg.solve(H, G.T.reshape(-1)).reshape(K, d1).T
        W -= step
    return W


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))


def influences(X, y, W, lam, x_t, y_t):
    """返回每条训练样本对 x_t 损失的 I = -g_test^T H^{-1} g_i（正 = 上权它让损失变大 = 有害）。"""
    K = W.shape[1]
    H = full_hessian(X, W, lam)
    Hinv = np.linalg.inv(H)
    pt = softmax(x_t @ W)
    Yt = np.zeros((1, K)); Yt[0, y_t] = 1
    g_test = np.outer(x_t[0], (pt - Yt)[0]).T.reshape(-1)
    gtr = np.array([grad_single(X[i], y[i], W).T.reshape(-1) for i in range(len(y))])
    return -(gtr @ Hinv @ g_test), pt[0]


def main():
    rng = np.random.default_rng(7)
    d, K, per = 24, 3, 120
    n = K * per
    mu = rng.normal(0, 1.3, (K, d))
    mu -= mu.mean(0)
    X = np.vstack([rng.normal(mu[k], 1.0, (per, d)) for k in range(K)])
    y = np.repeat(np.arange(K), per)
    Xf = feat(X)
    lam = 0.3

    W0 = train(Xf, y, lam)
    # 选一个「类 0 里最像类 2」的测试点
    cand = rng.normal(mu[0], 1.0, (400, d))
    p0 = softmax(feat(cand) @ W0)
    ti = int(np.argmax(p0[:, 2]))
    x_t = feat(cand[ti:ti + 1]); y_t = 0
    print(f"测试点：真实类 0，模型 p0={p0[ti,0]:.4f} p2={p0[ti,2]:.4f}")

    # --- 1) 影响函数 vs 真·留一（干净模型）---
    t0 = time.time()
    W = train(Xf, y, lam)
    infl, pt = influences(Xf, y, W, lam, x_t, y_t)
    t_infl = time.time() - t0

    t1 = time.time()
    loo = np.zeros(n)          # 删掉它之后测试损失的变化：正 = 损失变大（它有害）
    base_loss = -np.log(pt[y_t])
    for i in range(n):
        m = np.arange(n) != i
        Wi = train(Xf[m], y[m], lam, iters=25)
        loo[i] = -np.log(softmax(x_t @ Wi)[0][y_t] + 1e-12) - base_loss
    t_loo = time.time() - t1

    print(f"\n[干净模型] 影响函数 vs 真·留一（λ={lam}，n={n}）："
          f"Spearman={spearman(infl, -loo):+.4f}，Pearson={np.corrcoef(infl, -loo)[0,1]:+.4f}")
    top = lambda a, k=10: set(np.argsort(-a)[:k].tolist())
    print(f"Top-10 重合（都按「删掉它损失变大」排序）：{len(top(infl) & top(-loo))}/10")
    print(f"耗时：影响函数 {t_infl:.2f}s（1 次训练 + 1 次 75×75 求解） vs 留一 {t_loo:.2f}s（{n} 次重训）"
          f"，加速 {t_loo/t_infl:.0f}x")
    print(f"真·LOO 幅度 {loo.min():+.4f}..{loo.max():+.4f}；影响函数 {infl.min():+.4f}..{infl.max():+.4f}"
          f"（比值 ≈ 1/n = {1/n:.4f}）")
    for i in np.argsort(-infl)[:3]:
        print(f"  最有害 #{i} y={y[i]}：I={infl[i]:+.4f}，真 LOO={loo[i]:+.4f}")
    for i in np.argsort(infl)[:3]:
        print(f"  最有助 #{i} y={y[i]}：I={infl[i]:+.4f}，真 LOO={loo[i]:+.4f}")

    # --- 2) 投毒场景：12 条类 0 点被错标成类 2 ---
    Xp, yp = Xf.copy(), y.copy()
    z0 = np.where(y == 0)[0]
    poison = rng.choice(z0, 12, replace=False)
    yp[poison] = 2
    Wp = train(Xp, yp, lam)
    infl_p, ptp = influences(Xp, yp, Wp, lam, x_t, y_t)
    print(f"\n[投毒] 12 条类 0 标成类 2：测试点 p2 从 {pt[2]:.4f} 升到 {ptp[2]:.4f}，"
          f"损失 {-np.log(pt[y_t]):.4f} → {-np.log(ptp[y_t]):.4f}")
    rank = np.argsort(-infl_p)
    hit = sum(1 for i in rank[:12] if i in set(poison.tolist()))
    pos = {int(v): r for r, v in enumerate(rank)}
    pr = sorted(pos[int(i)] for i in poison)
    print(f"  投毒点在有害榜名次：{pr[:4]} … 中位 {np.median(pr):.0f}（随机期望 180），前 12 命中 {hit}/12")
    drop = set(int(i) for i in rank[:12])
    keep = [i for i in range(n) if i not in drop]
    Wc = train(Xp[keep], yp[keep], lam)
    p2r = rng.choice(n, 12, replace=False)
    keepr = [i for i in range(n) if i not in set(int(i) for i in p2r)]
    Wr = train(Xp[keepr], yp[keepr], lam)
    print(f"  按影响函数删 12 条：p2 {ptp[2]:.4f} → {softmax(x_t @ Wc)[0][2]:.4f}；"
          f"删随机 12 条：{softmax(x_t @ Wr)[0][2]:.4f}；命中投毒 {hit}/12")
    print(f"  12 条投毒点的 I 均值 {infl_p[poison].mean():+.4f}，全部 {n} 条均值 {infl_p.mean():+.4f}")

    # --- 3) 阻尼 λ 敏感性 ---
    print("\n[λ 敏感性] 影响函数 vs 真·留一（干净模型，同一个测试点）")
    for lam2 in (0.01, 0.1, 0.3, 1.0):
        W2 = train(Xf, y, lam2)
        infl2, pt2 = influences(Xf, y, W2, lam2, x_t, y_t)
        loo2 = np.zeros(n)
        for i in range(n):
            m = np.arange(n) != i
            Wi = train(Xf[m], y[m], lam2, iters=25)
            loo2[i] = -np.log(softmax(x_t @ Wi)[0][y_t] + 1e-12) + np.log(pt2[y_t] + 1e-12)
        print(f"  λ={lam2:<5} Spearman={spearman(infl2, -loo2):+.4f}  "
              f"Top-10 重合={len(top(infl2) & top(-loo2))}/10  "
              f"I 范围 {infl2.min():+.2f}..{infl2.max():+.2f}")


if __name__ == "__main__":
    main()
