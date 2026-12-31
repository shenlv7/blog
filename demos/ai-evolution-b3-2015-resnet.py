#!/usr/bin/env python3
"""ai-evolution-b3-2015-resnet.py
ResNet（He et al., arXiv:1512.03385）的机制演示：numpy 手写一个深度可控的 tanh 网络，
plain 与 residual 两种写法、同一套初始权重、完全相同的参数量，在同一个回归任务上比对。

三段：
  1) 深度对照：10 层时两种写法都收敛；60 层时 plain 停在目标方差、residual 继续降
  2) 深度 60 的训练曲线（每 150 步的 MSE）
  3) 训练/测试 MSE + 参数量（恒等捷径不增加参数）

本机 CPU、float64、无框架；是玩具规模的实测，不是 GPU/ImageNet 复现。
"""
import numpy as np

D, W, N = 16, 24, 256                      # 输入维 / 隐藏宽 / 样本数
STEPS, LR = 600, 3e-3


def make_data(n, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, D))
    y = 0.5 * (X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] - X[:, 4] * X[:, 5]
               + 0.5 * X[:, 6] ** 2 - 0.5 * X[:, 7] ** 2)
    return X, (y - y.mean()) / (y.std() + 1e-9)


X, y = make_data(N, 0)
Xte, yte = make_data(1024, 1)              # 训练分布的独立样本，只用于查过拟合


def init(L, seed=0):
    """两套网络用同一颗种子 -> 初始权重逐个元素相同。Xavier 尺度。"""
    r = np.random.default_rng(seed)
    ws = [r.normal(0, np.sqrt(2.0 / (D + W)), size=(D, W))]
    for _ in range(L - 1):
        ws.append(r.normal(0, np.sqrt(1.0 / W), size=(W, W)))
    wo = r.normal(0, np.sqrt(1.0 / W), size=(W, 1))
    return ws, wo


def n_params(ws, wo):
    return sum(w.size for w in ws) + wo.size


def forward(ws, wo, X, res, cache=False):
    h = np.tanh(X @ ws[0])
    hist = [(h, None)]                             # (层输出 h, 分支激活 tanh(hW))
    for Wm in ws[1:]:
        t = np.tanh(h @ Wm)
        h = h + t if res else t                    # 唯一的区别在这一行
        hist.append((h, t))
    out = (h @ wo).ravel()
    return (out, hist) if cache else out


def backprop(ws, wo, X, y, res):
    out, hist = forward(ws, wo, X, res, cache=True)
    g_out = (out - y) / len(y)                     # d(MSE)/d(out)
    gwo = hist[-1][0].T @ g_out[:, None]
    gh = g_out[:, None] @ wo.T
    gws = [None] * len(ws)
    for i in range(len(ws) - 1, 0, -1):
        t = hist[i][1]
        ga = gh * (1.0 - t ** 2)                   # 过 tanh 的导数
        gws[i] = hist[i - 1][0].T @ ga
        # plain: gh <- ga W^T ；residual: gh <- gh + ga W^T（多一条不衰减的加性通路）
        gh = gh + ga @ ws[i].T if res else ga @ ws[i].T
    gws[0] = X.T @ gh
    return gws, gwo


def train(L, res, steps=STEPS):
    ws, wo = init(L)
    ps = {("w%d" % i): w for i, w in enumerate(ws)}
    ps["o"] = wo
    m = {k: np.zeros_like(v) for k, v in ps.items()}
    v2 = {k: np.zeros_like(v) for k, v in ps.items()}
    curve = []
    for step in range(1, steps + 1):
        gws, gwo = backprop(ws, wo, X, y, res)
        gs = {("w%d" % i): gws[i] for i in range(L)}
        gs["o"] = gwo
        for k, p in ps.items():
            m[k] = 0.9 * m[k] + 0.1 * gs[k]
            v2[k] = 0.999 * v2[k] + 0.001 * gs[k] ** 2
            mh = m[k] / (1 - 0.9 ** step)
            vh = v2[k] / (1 - 0.999 ** step)
            p -= LR * mh / (np.sqrt(vh) + 1e-8)
        if step % 150 == 0:
            curve.append((step, float(np.mean((forward(ws, wo, X, res) - y) ** 2))))
    tr = float(np.mean((forward(ws, wo, X, res) - y) ** 2))
    te = float(np.mean((forward(ws, wo, Xte, res) - yte) ** 2))
    return {"curve": curve, "train": tr, "test": te, "params": n_params(ws, wo)}


R = {(L, res): train(L, res) for L in (10, 60) for res in (False, True)}

print("=" * 74)
print("1) 深度对照：同一颗随机种子、同一组初始权重、参数量相同")
print("   plain:   h <- tanh(hW)        residual: h <- h + tanh(hW)")
print("=" * 74)
print("  depth  写法        最终训练 MSE    参数量")
for L in (10, 60):
    for res in (False, True):
        r = R[(L, res)]
        print("  %5d  %-10s  %10.4f      %6d"
              % (L, "residual" if res else "plain", r["train"], r["params"]))

print()
print("=" * 74)
print("2) 深度 60 的训练曲线（全批次 MSE，Adam lr=%.0e，%d 步）" % (LR, STEPS))
print("=" * 74)
print("   step |   plain MSE  |  residual MSE")
for (s, a), (_, b) in zip(R[(60, False)]["curve"], R[(60, True)]["curve"]):
    print("   %4d |  %10.4f  |  %10.4f" % (s, a, b))

print()
print("=" * 74)
print("3) 训练集 / 独立测试集（1024 样本，同分布）")
print("=" * 74)
for name, key in (("plain-60", (60, False)), ("residual-60", (60, True))):
    r = R[key]
    print("  %-12s train %.4f   test %.4f" % (name, r["train"], r["test"]))
print("  目标 y 的方差 = %.4f（常数预测的 MSE 就等于它）" % float(np.var(y)))
