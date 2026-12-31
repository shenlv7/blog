#!/usr/bin/env python3
"""第 128 篇：流匹配 / 整流（rectified flow）—— 路径越直，采样步数越少。

纯 numpy 的 2D 玩具实验（不是图像模型实测，也不是 GPU 实测）：
  - 数据分布：1 圈 8 个高斯团（每团 std=0.06，半径 1）
  - 源分布  ：N(0, I)
  - 训练目标：流匹配的线性插值路径  x_t = (1-t)*x0 + t*x1,  v* = x1 - x0
  - 度量    ：α) 切片 Wasserstein-2 距离（经验样本，64 个随机方向）
              β) 轨迹直度 = ∫||v||dt / ||x1 - x0||（越接近 1 越直）
  - 对比    ：A 独立配对训练的模型 vs B 用 A 的 ODE 轨迹重新配对训练的模型（reflow 一次）
输出：/home/shenlv7/.hermes/home/scripts/blog_daily/128-flow-matching-rectified.out
"""
import numpy as np

H = 96
D = 2
R = 1.0
K = 8
STD = 0.06

# ---------- 数据 ----------
ANG = 2 * np.pi * np.arange(K) / K
CENTERS = np.stack([R * np.cos(ANG), R * np.sin(ANG)], 1)


def sample_data(n, rng):
    k = rng.integers(0, K, n)
    return CENTERS[k] + STD * rng.standard_normal((n, D))


def sample_source(n, rng):
    return rng.standard_normal((n, D))


# ---------- 网络 ----------
def init_mlp(rng):
    return {
        'W1': rng.standard_normal((D + 1, H)) * np.sqrt(2 / (D + 1)),
        'b1': np.zeros(H),
        'W2': rng.standard_normal((H, H)) * np.sqrt(2 / H),
        'b2': np.zeros(H),
        'W3': rng.standard_normal((H, D)) * np.sqrt(1 / H),
        'b3': np.zeros(D),
    }


def silu(z):
    s = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return z * s, s


def fwd(p, x, t):
    inp = np.concatenate([x, t[:, None]], 1)
    z1 = inp @ p['W1'] + p['b1']
    a1, s1 = silu(z1)
    z2 = a1 @ p['W2'] + p['b2']
    a2, s2 = silu(z2)
    return a2 @ p['W3'] + p['b3'], (inp, a1, a2, s1, s2)


def new_opt(p):
    return {k: [np.zeros_like(p[k]), np.zeros_like(p[k])] for k in p}


def adam_step(p, state, grads, lr, step, b1=0.9, b2=0.999, eps=1e-8):
    for k in p:
        m, v = state[k]
        m[:] = b1 * m + (1 - b1) * grads[k]
        v[:] = b2 * v + (1 - b2) * grads[k] ** 2
        p[k] -= lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)


def grad(p, x, t, v):
    B = x.shape[0]
    out, (inp, a1, a2, s1, s2) = fwd(p, x, t)
    d_out = 2.0 * (out - v) / (B * D)
    g = {'W3': a2.T @ d_out, 'b3': d_out.sum(0)}
    dz2 = (d_out @ p['W3'].T) * (s2 + a2 * (1 - s2))
    g['W2'] = a1.T @ dz2
    g['b2'] = dz2.sum(0)
    z1 = inp @ p['W1'] + p['b1']
    dz1 = (dz2 @ p['W2'].T) * (s1 + z1 * s1 * (1 - s1))
    g['W1'] = inp.T @ dz1
    g['b1'] = dz1.sum(0)
    return g


# ---------- 训练 ----------
def train(pair_fn, steps=3000, B=256, lr=2e-3, seed=0, log=None):
    rng = np.random.default_rng(seed)
    p = init_mlp(rng)
    st = new_opt(p)
    losses = []
    for s in range(1, steps + 1):
        x0, x1 = pair_fn(rng, B)
        t = rng.random(B)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        vt = x1 - x0
        out, _ = fwd(p, xt, t)
        losses.append(float(((out - vt) ** 2).mean()))
        g = grad(p, xt, t, vt)
        cur = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * s / steps)))
        adam_step(p, st, g, cur, s)
        if log and s % 1000 == 0:
            print(f"  step {s:5d}  loss {np.mean(losses[-500:]):.5f}", flush=True)
    return p, losses


def vel(p, x, tscalar):
    t = np.full(x.shape[0], tscalar)
    return fwd(p, x, t)[0]


def euler(p, x0, n):
    x = x0.copy()
    dt = 1.0 / n
    for i in range(n):
        x = x + dt * vel(p, x, i * dt)
    return x


def trajectory(p, x0, n=200):
    """返回轨迹终点、路径长度、直线位移、每步速度。"""
    x = x0.copy()
    dt = 1.0 / n
    L = np.zeros(x0.shape[0])
    for i in range(n):
        v = vel(p, x, i * dt)
        L += dt * np.linalg.norm(v, axis=1)
        x = x + dt * v
    return x, L


def sliced_w2(a, b, rng, nproj=64):
    """切片 W2（平方根）的经验估计：随机方向投影后比排序样本。"""
    d = a.shape[1]
    u = rng.standard_normal((d, nproj))
    u /= np.linalg.norm(u, axis=0, keepdims=True)
    pa = np.sort(a @ u, axis=0)
    pb = np.sort(b @ u, axis=0)
    w2sq = ((pa - pb) ** 2).mean(0)
    return float(np.sqrt(w2sq).mean())


def coverage(x, tol=0.25):
    d = np.linalg.norm(x[:, None, :] - CENTERS[None], axis=2)
    k = d.argmin(1)
    cnt = np.bincount(k, minlength=K) / len(x)
    return cnt


def report(name, p, rng_eval, data_test):
    x0 = sample_source(2048, rng_eval)
    print(f"\n[{name}]")
    print("steps | sliced W2")
    row = []
    for n in [1, 2, 4, 8, 16, 32, 64]:
        g = euler(p, x0, n)
        w2 = sliced_w2(g, data_test, np.random.default_rng(7))
        row.append(w2)
        print(f"{n:5d} | {w2:.4f}")
    end, L = trajectory(p, x0[:512], 200)
    disp = np.linalg.norm(end - x0[:512], axis=1)
    ratio = L / np.maximum(disp, 1e-9)
    cov = coverage(euler(p, x0, 64))
    print(f"  直度（200 步细积分, 512 样本）: mean {ratio.mean():.4f}  p50 {np.percentile(ratio,50):.4f}"
          f"  p10 {np.percentile(ratio,10):.4f}  max {ratio.max():.2f}")
    print(f"  8 团覆盖质量 (min/max): {cov.min():.4f} / {cov.max():.4f}  (目标 0.125)")
    return row, float(ratio.mean())


def main():
    rng_eval = np.random.default_rng(1234)
    data_test = sample_data(2048, np.random.default_rng(42))
    data_test0 = sample_data(2048, np.random.default_rng(43))
    print(f"[data] 切片 W2 的有限样本噪声地板（两批独立数据样本）: "
          f"{sliced_w2(data_test, data_test0, np.random.default_rng(7)):.4f}")

    print("\n=== A. 独立配对（随机 x0,x1）训练的流匹配 ===")
    pA, lA = train(lambda r, B: (sample_source(B, r), sample_data(B, r)), steps=3000, seed=0, log=True)
    rowA, sA = report("A 独立配对", pA, rng_eval, data_test)

    print("\n=== B. reflow：用 A 的 ODE 轨迹把 (x0, x1) 配死，再训一次 ===")
    rng_p = np.random.default_rng(2026)
    N_PAIR = 40000
    x0p = sample_source(N_PAIR, rng_p)
    x1p = euler(pA, x0p, 64)
    disp = np.linalg.norm(x1p - x0p, axis=1)

    def pairB(r, B):
        idx = r.integers(0, N_PAIR, B)
        return x0p[idx], x1p[idx]

    pB, lB = train(pairB, steps=3000, seed=1, log=True)
    rowB, sB = report("B reflow-1", pB, rng_eval, data_test)

    print("\n=== C. 再来一轮 reflow ===")
    x1p2 = euler(pB, x0p, 64)
    x0p2 = x0p

    def pairC(r, B):
        idx = r.integers(0, N_PAIR, B)
        return x0p2[idx], x1p2[idx]

    pC, lC = train(pairC, steps=3000, seed=2)
    rowC, sC = report("C reflow-2", pC, rng_eval, data_test)

    print("\n[汇总] 每步数下的 sliced W2（越小越好）")
    print("steps |  A 独立配对 | B reflow-1 | C reflow-2")
    for i, n in enumerate([1, 2, 4, 8, 16, 32, 64]):
        print(f"{n:5d} | {rowA[i]:.4f} | {rowB[i]:.4f} | {rowC[i]:.4f}")
    print(f"\n[汇总] 直度 mean: A {sA:.4f}  B {sB:.4f}  C {sC:.4f}")
    print(f"[汇总] 1 步 W2: A {rowA[0]:.4f} -> B {rowB[0]:.4f} -> C {rowC[0]:.4f}")
    print(f"[汇总] 训练 loss 末 500 步: A {np.mean(lA[-500:]):.5f}  B {np.mean(lB[-500:]):.5f}  C {np.mean(lC[-500:]):.5f}")

    # 传输代价 E||x1 - x0||^2（Liu 等 2022 证明 reflow 单调不增）
    ra = np.random.default_rng(99)
    tc_a = float(((sample_data(N_PAIR, ra) - sample_source(N_PAIR, ra)) ** 2).sum(1).mean())
    tc_b = float(((x1p - x0p) ** 2).sum(1).mean())
    tc_c = float(((x1p2 - x0p2) ** 2).sum(1).mean())
    print(f"[汇总] 传输代价 E||x1-x0||^2（独立配对 A / reflow-1 / reflow-2）: "
          f"{tc_a:.4f} / {tc_b:.4f} / {tc_c:.4f}")

    # 种子稳健性：A 换个种子重训一次
    print("\n=== D. A 换种子（seed=3）重训，检验不是运气 ===")
    pD, lD = train(lambda r, B: (sample_source(B, r), sample_data(B, r)), steps=3000, seed=3)
    rowD, sD = report("D 独立配对 seed=3", pD, rng_eval, data_test)
    print(f"[种子稳健性] A seed=0 1步/64步 W2 {rowA[0]:.4f}/{rowA[-1]:.4f} 直度 {sA:.4f}；"
          f"seed=3 {rowD[0]:.4f}/{rowD[-1]:.4f} 直度 {sD:.4f}")

    print("\n注：本实验为 2D 纯 numpy 玩具模拟，非图像生成模型实测、非 GPU 实测。")


if __name__ == '__main__':
    main()
