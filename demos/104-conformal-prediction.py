#!/usr/bin/env python3
"""第 104 篇：共形预测（split conformal）——用校准集把覆盖率钉在 1-alpha。

任务：4 类二维高斯，边界重叠。模型：二次特征的多项式 softmax 回归（纯 numpy）。
对比三种给「预测集合」的办法：
  1) top-1：只给最大概率那一类
  2) 固定阈值：概率 >= 1-alpha 的类全收（工程里最常见的写法）
  3) split conformal：用 500 个校准样本估分数的 (1-alpha) 分位数
报告测试集覆盖率与平均集合大小，5 个随机种子。
"""
import numpy as np

K = 4
MEANS = np.array([[0.0, 0.0], [2.2, 0.7], [1.0, 2.1], [3.0, 2.3]])
SD = 1.0
ALPHAS = [0.20, 0.10, 0.05]
SEEDS = [0, 1, 2, 3, 4]
N_TRAIN, N_CAL, N_TEST = 4000, 500, 5000


def sample(n, rng):
    y = rng.integers(0, K, n)
    x = MEANS[y] + rng.normal(0, SD, (n, 2))
    return x, y


def feats(x):
    a, b = x[:, 0], x[:, 1]
    return np.stack([a, b, a * a, b * b, a * b, np.ones_like(a)], 1)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train(x, y, steps=3000, lr=0.5, l2=1e-3):
    X = feats(x)
    W = np.zeros((X.shape[1], K))
    for _ in range(steps):
        P = softmax(X @ W)
        P[np.arange(len(y)), y] -= 1.0
        G = X.T @ P / len(y) + l2 * W
        W -= lr * G
    return W


def probs(W, x):
    return softmax(feats(x) @ W)


def one_seed(seed):
    rng = np.random.default_rng(seed)
    xtr, ytr = sample(N_TRAIN, rng)
    xc, yc = sample(N_CAL, rng)
    xte, yte = sample(N_TEST, rng)
    W = train(xtr, ytr)
    pc, pte = probs(W, xc), probs(W, xte)
    n = len(yc)
    rows = []
    for a in ALPHAS:
        # LAC 分数：1 - 真实类概率
        s = 1.0 - pc[np.arange(n), yc]
        # 有限样本修正后的分位数下标
        k = int(np.ceil((n + 1) * (1 - a)))
        q = np.sort(s)[min(k, n) - 1]
        conf_set = pte >= 1.0 - q
        naive_set = pte >= 1.0 - a
        # 兜底：阈值筛完是空集就退回全集，保证不说错
        backoff = naive_set.copy()
        empty = ~backoff.any(1)
        backoff[empty] = True
        # 核集（nucleus）：按概率降序收到累计 >= 1-alpha 为止
        order = np.argsort(-pte, 1)
        csum = np.cumsum(np.take_along_axis(pte, order, 1), 1)
        take = np.minimum((csum < 1 - a).sum(1) + 1, K)
        nuc = np.zeros_like(pte, dtype=bool)
        for i in range(len(yte)):
            nuc[i, order[i, :take[i]]] = True
        top1 = pte.argmax(1)
        rows.append({
            "alpha": a,
            "q": q,
            "cov_conf": conf_set[np.arange(len(yte)), yte].mean(),
            "size_conf": conf_set.sum(1).mean(),
            "cov_naive": naive_set[np.arange(len(yte)), yte].mean(),
            "size_naive": naive_set.sum(1).mean(),
            "cov_backoff": backoff[np.arange(len(yte)), yte].mean(),
            "size_backoff": backoff.sum(1).mean(),
            "cov_nuc": nuc[np.arange(len(yte)), yte].mean(),
            "size_nuc": nuc.sum(1).mean(),
            "cov_top1": (top1 == yte).mean(),
        })
    # 类别条件覆盖率（alpha=0.1，共形）
    a = 0.10
    s = 1.0 - pc[np.arange(n), yc]
    k = int(np.ceil((n + 1) * (1 - a)))
    q = np.sort(s)[min(k, n) - 1]
    conf_set = pte >= 1.0 - q
    per_class = [conf_set[yte == c, c].mean() for c in range(K)]
    return rows, per_class


if __name__ == "__main__":
    all_rows, per_class_all = [], []
    for seed in SEEDS:
        rows, pc = one_seed(seed)
        all_rows.append(rows)
        per_class_all.append(pc)
    print(f"训练 {N_TRAIN} / 校准 {N_CAL} / 测试 {N_TEST}，{K} 类，5 个种子均值")
    print(f"{'alpha':>5} {'q':>6} {'共形覆盖':>8} {'集合':>5} {'阈值覆盖':>8} {'兜底覆盖':>8} {'集合':>5} {'核集覆盖':>8} {'集合':>5} {'top1':>6}")
    for i, a in enumerate(ALPHAS):
        r = [all_rows[s][i] for s in range(len(SEEDS))]
        m = lambda key: np.mean([x[key] for x in r])
        print(f"{a:5.2f} {m('q'):6.3f} {m('cov_conf'):8.3f} {m('size_conf'):5.2f} "
              f"{m('cov_naive'):8.3f} {m('cov_backoff'):8.3f} {m('size_backoff'):5.2f} "
              f"{m('cov_nuc'):8.3f} {m('size_nuc'):5.2f} {m('cov_top1'):6.3f}")
    pcm = np.mean(np.array(per_class_all), 0)
    print("alpha=0.10 共形的类别条件覆盖率：" + "  ".join(f"类{c}={pcm[c]:.3f}" for c in range(K)))
