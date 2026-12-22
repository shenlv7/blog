"""120 · 标签平滑的 0.91 天花板
纯 numpy 两层 MLP，10 类高斯簇数据。对比 eps=0 / eps=0.1 在干净标签与 20% 噪声标签下的
测试准确率、ECE、平均最大置信度与「正确类 - 次大类」logit 间距。
运行：python3 120-label-smoothing-ceiling.py   （约 30 秒，CPU）
"""
import numpy as np

K, D, HID = 10, 32, 64


def make_data(n_per=120, noise_frac=0.0, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1.0, (K, D)) * 0.8
    Xtr = np.vstack([mu[k] + rng.normal(0, 1.0, (n_per, D)) for k in range(K)]).astype(np.float32)
    ytr = np.repeat(np.arange(K), n_per)
    Xte = np.vstack([mu[k] + rng.normal(0, 1.0, (400, D)) for k in range(K)]).astype(np.float32)
    yte = np.repeat(np.arange(K), 400)
    if noise_frac > 0:
        flip = rng.random(len(ytr)) < noise_frac
        ytr = ytr.copy()
        ytr[flip] = (ytr[flip] + rng.integers(1, K, flip.sum())) % K
    return Xtr, ytr, Xte, yte, np.repeat(np.arange(K), n_per)


def forward(P, X):
    W1, b1, W2, b2 = P
    pre = X @ W1 + b1
    h = np.maximum(pre, 0)
    z = h @ W2 + b2
    return pre, h, z


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True), z


def train(X, y, eps=0.0, steps=1500, lr=3e-3, seed=3):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / D), (D, HID)).astype(np.float32)
    W2 = rng.normal(0, np.sqrt(2 / HID), (HID, K)).astype(np.float32)
    P = [W1, np.zeros(HID, np.float32), W2, np.zeros(K, np.float32)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    T = np.full((len(X), K), eps / K, np.float32)
    T[np.arange(len(X)), y] += 1 - eps           # (1-ε) 留在正确类，ε 均分给 K 个类
    for t in range(1, steps + 1):
        pre, h, z = forward(P, X)
        p, _ = softmax(z)
        dz = (p - T) / len(X)
        gW2, gb2 = h.T @ dz, dz.sum(0)
        dh = dz @ P[2].T
        dh[pre <= 0] = 0
        gW1, gb1 = X.T @ dh, dh.sum(0)
        for i, g in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return P


def ece(p, y, bins=15):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return tot


def report(P, X, y, y_check=None):
    _, _, z = forward(P, X)
    p, z = softmax(z)
    gap = z[np.arange(len(y)), y] - np.sort(z, 1)[:, -2]   # 正确类 vs 次大类
    y_chk = y if y_check is None else y_check
    return dict(acc=(p.argmax(1) == y_chk).mean(), ece=ece(p, y),
                conf=p.max(1).mean(), gap=gap.mean(), p=p)


def loss_floor(eps):
    return -(1 - eps + eps / K) * np.log(1 - eps + eps / K) - (K - 1) * (eps / K) * np.log(eps / K)


def ceiling(eps):
    return np.log((1 - eps) / (eps / K)) if eps > 0 else np.inf


print(f"理论：ε=0.1 时正确类目标概率 {1-0.1+0.1/K:.3f}，"
      f"logit 间距天花板 ln(0.91/0.01)={ceiling(0.1):.2f}，loss 下限 {loss_floor(0.1):.3f}")
print(f"{'eps':>4} {'noise':>5} {'acc_tr*':>8} {'acc_te':>7} {'ECE':>6} {'meanConf':>9} {'gap':>6}")
for noise in (0.0, 0.2):
    for eps in (0.0, 0.1):
        Xtr, ytr, Xte, yte, yclean = make_data(noise_frac=noise, seed=7 if noise == 0 else 11)
        P = train(Xtr, ytr, eps=eps)
        tr = report(P, Xtr, ytr, yclean)
        te = report(P, Xte, yte)
        print(f"{eps:4.1f} {noise:5.1f} {tr['acc']:8.3f} {te['acc']:7.3f} {te['ece']:6.3f} "
              f"{te['conf']:9.3f} {te['gap']:6.2f}")

# 天花板检查：训练到收敛，eps=0.1 的间距分布逼近 4.51
Xtr, ytr, Xte, yte, yclean = make_data(seed=7)
P = train(Xtr, ytr, eps=0.1, steps=3000)
_, _, z = forward(P, Xtr)
p, _ = softmax(z)
gap = z[np.arange(len(ytr)), ytr] - np.sort(z, 1)[:, -2]
T = np.full_like(p, 0.1 / K)
T[np.arange(len(ytr)), ytr] += 0.9
loss = -(T * np.log(p + 1e-12)).sum(1).mean()
print(f"\neps=0.1 / 3000 步：训练 loss {loss:.3f}（下限 {loss_floor(0.1):.3f}）"
      f"，train gap 均值 {gap.mean():.2f} / p90 {np.percentile(gap, 90):.2f}（天花板 {ceiling(0.1):.2f}）"
      f"，train 平均最大概率 {p.max(1).mean():.3f}（目标 0.910）")
print("* acc_tr 按干净标签算，20% 噪声档的记忆上限是 0.800")
