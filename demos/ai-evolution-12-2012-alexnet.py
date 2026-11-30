#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AlexNet 的两个可复现零件（纯 numpy，CPU 上跑）：
  1) ReLU 与 tanh 在同一个卷积网络上，收敛到 90% 训练准确率各要多少步
  2) 单网与 5 网预测平均的测试集 top-1 准确率差多少

这是 10 类合成条形图任务上的小网络，不是 GPU / ImageNet 实测；
它验证的是机制方向，不替代论文里的 CIFAR-10 / ILSVRC 数字。
"""
import time
import numpy as np

SIZE, K = 16, 5          # 16x16 灰度图，5x5 卷积核
N_CLASS = 10
POS = [(2, 1 + 3 * c) for c in range(5)] + [(10, 1 + 3 * c) for c in range(5)]
# 类 c 的图案 = 3x3 亮块，位置取自 POS，训练/测试时再随机平移 ±1 像素


def make_data(per_class, seed, noise=0.55):
    r = np.random.default_rng(seed)
    n = per_class * N_CLASS
    X = r.normal(0, noise, (n, 1, SIZE, SIZE)).astype(np.float32)
    y = np.zeros(n, dtype=np.int64)
    k = 0
    for c, (row, col) in enumerate(POS):
        for _ in range(per_class):
            dr, dc = r.integers(-1, 2, 2)
            rr, cc = row + dr, col + dc
            X[k, 0, rr:rr + 3, cc:cc + 3] += 1.0
            y[k] = c
            k += 1
    return X, y


def im2col(x):
    n = x.shape[0]
    win = np.lib.stride_tricks.sliding_window_view(x, (K, K), axis=(2, 3))
    return win.transpose(0, 2, 3, 1, 4, 5).reshape(n, -1, K * K)


def col2im(dcols, xshape):
    n, c, h, w = xshape
    ho, wo = h - K + 1, w - K + 1
    d = dcols.reshape(n, ho, wo, c, K, K)
    dx = np.zeros(xshape, np.float32)
    for i in range(ho):
        for j in range(wo):
            dx[:, :, i:i + K, j:j + K] += d[:, i, j]
    return dx


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Net:
    """conv(4@5x5) -> act -> maxpool(2) -> fc(144->10)"""

    def __init__(self, act="relu", seed=0):
        r = np.random.default_rng(seed)
        self.act = act
        self.W1 = r.normal(0, 0.05, (4, K * K)).astype(np.float32)
        self.b1 = np.zeros(4, np.float32)
        self.W2 = r.normal(0, 0.02, (4 * 6 * 6, N_CLASS)).astype(np.float32)
        self.b2 = np.zeros(N_CLASS, np.float32)

    def fwd(self, x, train=False):
        n = x.shape[0]
        cols = im2col(x)
        z1 = cols @ self.W1.T + self.b1
        a1 = np.maximum(z1, 0) if self.act == "relu" else np.tanh(z1)
        p = a1.reshape(n, 6, 2, 6, 2, 4)
        pool = p.max(axis=(2, 4))
        mask = (p == pool[:, :, None, :, None, :])
        cnt = mask.sum(axis=(2, 4), keepdims=True)
        flat = pool.reshape(n, -1)
        probs = softmax(flat @ self.W2 + self.b2)
        if train:
            self.cache = (x, cols, z1, a1, mask, cnt, flat, probs)
        return probs

    def step(self, x, y, lr):
        n = x.shape[0]
        x0, cols, z1, a1, mask, cnt, flat, probs = self.cache
        dlog = probs.copy()
        dlog[np.arange(n), y] -= 1.0
        dlog /= n
        self.W2 -= lr * (flat.T @ dlog)
        self.b2 -= lr * dlog.sum(0)
        dpool = (dlog @ self.W2.T).reshape(n, 6, 1, 6, 1, 4)
        dp = mask * dpool / cnt
        dz1 = dp.reshape(n, -1, 4)
        if self.act == "relu":
            dz1 = dz1 * (z1 > 0)
        else:
            dz1 = dz1 * (1 - a1 * a1)
        self.W1 -= lr * np.einsum("nhp,nho->op", cols, dz1)
        self.b1 -= lr * dz1.sum(axis=(0, 1))
        dx = col2im(dz1 @ self.W1, x.shape)   # 只为完整性保留，不参与更新


def accuracy(net, X, y):
    pred = net.fwd(X).argmax(1)
    return float((pred == y).mean())


def train(act, lr, Xtr, ytr, epochs=20, seed=0):
    net = Net(act, seed)
    r = np.random.default_rng(seed + 99)
    steps = 0
    hit_epoch = None
    for ep in range(1, epochs + 1):
        order = r.permutation(len(Xtr))
        for s in range(0, len(Xtr) - 31, 32):
            idx = order[s:s + 32]
            net.fwd(Xtr[idx], train=True)
            net.step(Xtr[idx], ytr[idx], lr)
            steps += 1
        if accuracy(net, Xtr, ytr) >= 0.90 and hit_epoch is None:
            hit_epoch, hit_steps = ep, steps
    return net, hit_steps if hit_epoch else None


if __name__ == "__main__":
    t0 = time.time()
    Xtr, ytr = make_data(150, seed=1)
    Xte, yte = make_data(50, seed=2)
    print(f"任务: {N_CLASS} 类合成条形图 {SIZE}x{SIZE}, 训练 {len(Xtr)} / 测试 {len(Xte)}")
    print("设备: numpy CPU; 非 GPU、非 ImageNet 实测\n")

    print("[1] 两种激活函数，各自扫一遍学习率，看第几轮达到 90% 训练准确率")
    best = {}
    for act in ("relu", "tanh"):
        for lr in (0.003, 0.01, 0.03):
            _, it = train(act, lr, Xtr, ytr)
            if it is not None:
                best[act] = min(best.get(act, 10 ** 9), it)
                print(f"  {act:4s} lr={lr:<5} -> 第 {it} 步")
            else:
                print(f"  {act:4s} lr={lr:<5} -> 20 轮内未到 90%")
    if len(best) == 2:
        print(f"  ReLU 最快 {best['relu']} 步, tanh 最快 {best['tanh']} 步, "
              f"倍数 {best['tanh'] / best['relu']:.1f}x")
    print()

    print("[2] 5 个不同随机种子的网络，单网 vs 概率平均")
    lr = 0.03
    nets = [train("relu", lr, Xtr, ytr, seed=s)[0] for s in range(5)]
    single = [accuracy(n, Xte, yte) for n in nets]
    ens = np.mean([n.fwd(Xte) for n in nets], axis=0).argmax(1)
    acc_ens = float((ens == yte).mean())
    print("  单网测试准确率: " + ", ".join(f"{a:.3f}" for a in single))
    print(f"  单网平均 {np.mean(single):.3f} | 5 网集成 {acc_ens:.3f}")
    print(f"\n总耗时 {time.time() - t0:.1f}s")
