#!/usr/bin/env python3
"""125 | logit 增长的三种闸门：attention softcap / z-loss / weight decay。

A: 注意力行里 logit 被放大 g 倍时，行熵与梯度怎么走；C*tanh(x/C)（C=50）把它压在哪。
B: 输出层 logit 漂移：10 类 2D 可分数据上的线性 softmax，4000 步 Adam，
   对比 无约束 / z-loss 1e-4 / L2 1e-3，跟踪 gap、max|z|、logZ。
纯 numpy，无 GPU，不是 LLM 实测。
"""
import numpy as np

rng = np.random.default_rng(20261228)


def softmax(S):
    S = S - S.max(-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(-1, keepdims=True)


def cap(S, C):
    return C * np.tanh(S / C)


# ---------------- A. attention logit softcap ----------------
print("== A 注意力行：logit 放大 g 倍，raw vs 软上限 C=50 ==")
N, M, d = 256, 1024, 64
q = rng.standard_normal((N, d))
k = rng.standard_normal((M, d))
S0 = q @ k.T / np.sqrt(d)          # 正常初始化下的量级：std ≈ 1
print(f"  初始行内最大 |logit| 均值 {np.abs(S0).max(-1).mean():.2f}；"
      f"此时 max|cap(x)-x| = {np.abs(cap(S0, 50.0) - S0).max():.2e}")
print(f"{'g':>5} {'mode':>6} {'max|s|':>8} {'H(bits)':>9} {'pmax':>9} {'||dL/dS_raw||':>13}")
for g in [1, 4, 16, 64, 256]:
    S = S0 * g
    for mode, Sc in [("raw", S), ("cap50", cap(S, 50.0))]:
        P = softmax(Sc)
        H = -(P * np.log2(P + 1e-300)).sum(-1).mean()
        pmax = P.max(-1).mean()
        t = Sc.argmax(-1)
        G = P.copy()
        G[np.arange(N), t] -= 1.0           # L = -log p_t 对分数的梯度
        if mode == "cap50":
            G = G * (1.0 - np.tanh(S / 50.0) ** 2)   # 链式法则多一个 tanh 导数
        gn = np.linalg.norm(G, axis=-1).mean()
        print(f"{g:>5} {mode:>6} {np.abs(S).max():>8.2f} {H:>9.4f} {pmax:>9.6f} {gn:>13.3e}")

print("\ntanh 软上限的导数衰减（1 - tanh(x/50)^2）:")
for x in [50, 100, 150, 200]:
    print(f"  |x| = {x:>3} (={x/50:.0f}C): 通过率 {1 - np.tanh(x / 50.0) ** 2:.5f}")

# ---------------- B. output logit drift ----------------
V, D, R, NOISE = 10, 2, 1.2, 0.15
ang = np.arange(V) * 2 * np.pi / V
mu = R * np.stack([np.cos(ang), np.sin(ang)], 1)


def make(n_per, flip, seed):
    r = np.random.default_rng(seed)
    X = np.concatenate([mu[c] + NOISE * r.standard_normal((n_per, D)) for c in range(V)])
    y = np.repeat(np.arange(V), n_per)
    if flip > 0:
        m = r.random(len(y)) < flip
        y = y.copy()
        y[m] = r.integers(0, V, m.sum())
    p = r.permutation(len(y))
    return X[p], y[p]


Xte, yte = make(200, 0.0, 2)


def run(flip, lam_z=0.0, lam_l2=0.0, steps=4000, lr=0.03, seed=0):
    Xtr, ytr = make(200, flip, 1)
    Ytr = np.eye(V)[ytr]
    n = len(ytr)
    r = np.random.default_rng(seed)
    W = r.standard_normal((D, V)) * 0.01
    b = np.zeros(V)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    traj = []
    for t in range(1, steps + 1):
        Z = Xtr @ W + b
        P = softmax(Z)
        lse = np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1)) + Z.max(1)
        G = (P - Ytr) / n
        if lam_z:
            G = G + lam_z * 2.0 * lse[:, None] * P / n   # d(logZ^2)/dz = 2 logZ * p
        gW = Xtr.T @ G + lam_l2 * W
        gb = G.sum(0)
        for p_, g_, m_, v_ in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m_[:] = 0.9 * m_ + 0.1 * g_
            v_[:] = 0.999 * v_ + 0.001 * g_ ** 2
            p_ -= lr * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
        if t in (500, 2000, 4000):
            Zc = Xtr @ W + b
            traj.append((t, np.abs(Zc).max(), np.ptp(Zc, axis=1).mean(),
                         np.log(np.exp(Zc).sum(1)).mean()))
    Ztr = Xtr @ W + b
    Zte = Xte @ W + b
    Pte = softmax(Zte)
    acc = (Pte.argmax(1) == yte).mean()
    conf = Pte.max(1)
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            ece += m.mean() * abs((Pte.argmax(1) == yte)[m].mean() - conf[m].mean())
    ce = -np.log(Pte[np.arange(len(yte)), yte] + 1e-300).mean()
    return dict(acc=acc, ece=ece, ce=ce, gap=np.ptp(Zte, axis=1).mean(), conf=conf.mean(),
                maxz=np.abs(Zte).max(), lse=np.log(np.exp(Ztr).sum(1)).mean(),
                wn=np.linalg.norm(W), traj=traj)


for flip in (0.0, 0.05):
    print(f"\n== B 输出层 logit 漂移（训练标签噪声 {flip:.0%}，4000 步 Adam lr=0.03） ==")
    print(f"{'control':>12} {'acc':>7} {'conf':>7} {'ECE':>7} {'CE':>7} {'gap':>7} {'max|z|':>7} {'logZ':>8} {'||W||':>7}")
    for name, kw in [("raw", {}), ("z-loss 1e-4", dict(lam_z=1e-4)),
                     ("z-loss 1e-3", dict(lam_z=1e-3)), ("L2 1e-3", dict(lam_l2=1e-3))]:
        r = run(flip, **kw)
        print(f"{name:>12} {r['acc']:>7.4f} {r['conf']:>7.4f} {r['ece']:>7.4f} {r['ce']:>7.4f} "
              f"{r['gap']:>7.2f} {r['maxz']:>7.2f} {r['lse']:>8.2f} {r['wn']:>7.2f}")
        print("             " + "  ".join(
            f"t={t}: max|z|={mx:.1f} gap={gp:.1f} logZ={lz:.1f}" for t, mx, gp, lz in r["traj"]))

Zc = rng.standard_normal((64, V)) * 20
Pc = softmax(Zc)
Yc = np.eye(V)[rng.integers(0, V, 64)]
Gce = Pc - Yc
print(f"\n平移方向没有恢复力：交叉熵梯度 ∂L/∂z = p − y 逐行求和 = "
      f"{np.abs(Gce.sum(1)).max():.2e}（< 机器精度）；"
      f"softmax(z+c) 与 softmax(z) 最大差 = {np.abs(softmax(Zc + 7.0) - Pc).max():.2e}")
