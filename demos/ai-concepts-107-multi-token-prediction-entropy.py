#!/usr/bin/env python3
"""
多 token 预测（MTP）到底买到了什么：主头精度 vs 草稿命中率。

任务：x_{t+1} = (x_t + s_t) mod V，s_t 以概率 p 取 1，否则在 {2..V-1} 均匀。
p 控制条件熵 H(x_{t+1}|x_t)：p=1 时完全可预测，p=1/V 时接近均匀。
模型：两 token 窗口 -> 两层 tanh MLP 主干 -> K 个预测头，等权 CE，纯 numpy 手写反传。
测两件事：
  1) 主头（预测 x_{t+1}）的验证准确率：K=1 与 K=4 差多少
  2) 第 k 个头的草稿命中率 a_k = P(argmax 头k == 真实 x_{t+k+1})，
     端到端吞吐 token 倍数 = 1 + sum_k a_k（1 次前向出 1 + 命中的草稿数）
本脚本是 CPU 上的算法模拟，不含 GPU 实测，也不计 kernel 启动与带宽。
"""
import numpy as np

V, D, H = 24, 20, 64
T, BATCH, STEPS, LR = 12, 128, 500, 3e-3
SEEDS = [0, 1, 2]
KMAX = 4


def make_data(n_seq, rng, p):
    x = rng.integers(0, V, n_seq)
    xs = [x]
    for _ in range(T - 1):
        keep = rng.random(n_seq) < p
        s = np.where(keep, 1, rng.integers(2, V, n_seq))
        x = (x + s) % V
        xs.append(x)
    return np.stack(xs, axis=1)


def windows(seq, K):
    i0, i1, tg = [], [], [[] for _ in range(K)]
    for t in range(1, T - K):
        i0.append(seq[:, t - 1]); i1.append(seq[:, t])
        for k in range(K):
            tg[k].append(seq[:, t + 1 + k])
    return (np.concatenate(i0), np.concatenate(i1),
            [np.concatenate(y) for y in tg])


def ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(n), y] -= 1.0; d /= n
    return loss, d


def run(K, p, seed, steps=STEPS):
    rng = np.random.default_rng(seed)
    tr, va = make_data(1200, rng, p), make_data(600, rng, p)
    a, b, tg = windows(tr, K)
    ja, jb, vg = windows(va, K)

    E = rng.normal(0, .1, (V, D))
    W1 = rng.normal(0, 1 / np.sqrt(2 * D), (2 * D, H)); b1 = np.zeros(H)
    W2 = rng.normal(0, 1 / np.sqrt(H), (H, H)); b2 = np.zeros(H)
    Wh = [rng.normal(0, 1 / np.sqrt(H), (H, V)) for _ in range(K)]
    bh = [np.zeros(V) for _ in range(K)]
    ps = [E, W1, b1, W2, b2] + Wh + bh
    m = [np.zeros_like(x) for x in ps]; v = [np.zeros_like(x) for x in ps]

    def fwd(a_, b_):
        ea, eb = E[a_], E[b_]
        z1 = np.concatenate([ea, eb], 1) @ W1 + b1
        h1 = np.tanh(z1)
        r = np.tanh(h1 @ W2 + b2)
        return ea, eb, z1, h1, r, [r @ W + bb for W, bb in zip(Wh, bh)]

    n = len(a)
    for step in range(steps):
        sel = rng.integers(0, n, BATCH)
        ea, eb, z1, h1, r, lo = fwd(a[sel], b[sel])
        dr = np.zeros_like(r)
        gWh = [None] * K; gbh = [None] * K
        for k in range(K):
            _, dl = ce(lo[k], tg[k][sel])
            gWh[k] = r.T @ dl; gbh[k] = dl.sum(0)
            dr += dl @ Wh[k].T / K
        dz2 = dr * (1 - r ** 2)
        gW2 = h1.T @ dz2; gb2 = dz2.sum(0)
        dz1 = (dz2 @ W2.T) * (1 - h1 ** 2)
        dcat = dz1 @ W1.T
        gW1 = np.concatenate([ea, eb], 1).T @ dz1; gb1 = dz1.sum(0)
        gE = np.zeros_like(E)
        np.add.at(gE, a[sel], dcat[:, :D]); np.add.at(gE, b[sel], dcat[:, D:])
        gs = [gE, gW1, gb1, gW2, gb2] + gWh + gbh
        for i, (pp, g) in enumerate(zip(ps, gs)):
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g * g
            mh = m[i] / (1 - .9 ** (step + 1)); vh = v[i] / (1 - .999 ** (step + 1))
            pp -= LR * mh / (np.sqrt(vh) + 1e-8)

    _, _, _, _, _, lg = fwd(ja, jb)
    acc1 = (lg[0].argmax(1) == vg[0]).mean()
    l1, _ = ce(lg[0], vg[0])
    hit = [(lg[k].argmax(1) == vg[k]).mean() for k in range(K)]
    return acc1, l1, hit


def entropy(p):
    """H(x_{t+1}|x_t)，单位 bit；s=1 概率 p，其余在 V-2 个值上均匀。"""
    q = (1 - p) / (V - 2)
    parts = [(p, p)] + [(q, q)] * (V - 2)
    return -sum(pv * np.log2(pv) for pv, _ in parts if pv > 0)


if __name__ == "__main__":
    print(f"词表 {V}，序列长 {T}，随机猜 {1/V:.3f}，"
          f"K={KMAX} 时主干 {V*D*2 + 2*D*H + H*H:,} 参数，"
          f"每个附加头 {H*V:,} 参数")
    print(f"{'p':>5} {'H(bit)':>7} {'K':>2} {'acc':>7} {'±std':>7} {'CE':>6} "
          f"{'a1':>6} {'a2':>6} {'a3':>6} {'a4':>6} {'x吞吐':>6}")
    grid = [1.0, 0.9, 0.8, 0.5, 0.25]
    out = {}
    for p in grid:
        for K in (1, KMAX):
            res = [run(K, p, s) for s in SEEDS]
            acc = np.array([r[0] for r in res])
            l1 = np.array([r[1] for r in res])
            # 每个种子一条 hit 列表
            hits = np.array([list(r[2]) + [np.nan] * (KMAX - K) for r in res], dtype=float)
            am = np.nanmean(hits, axis=0)
            nshow = K
            cells = " ".join(f"{am[k]:>6.3f}" if k < nshow else f"{'-':>6}"
                             for k in range(KMAX))
            mult = 1 + np.nansum(am) if K > 1 else 1.0
            print(f"{p:>5} {entropy(p):>7.3f} {K:>2} {acc.mean():>7.4f} "
                  f"{acc.std():>7.4f} {l1.mean():>6.3f} {cells} {mult:>6.2f}")
            out[(p, K)] = (acc.mean(), acc.std(), am, mult)
    print("\n主头精度差（K=4 减 K=1）：")
    for p in grid:
        d = out[(p, KMAX)][0] - out[(p, 1)][0]
        print(f"  p={p:<5} Δacc = {d:+.4f}")
