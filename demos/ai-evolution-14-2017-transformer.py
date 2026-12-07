#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ai-evolution 第 14 期 demo：2017, Attention Is All You Need
A. 标度点积注意力，与三重循环参考实现对照（数值校验）
B. 为什么除以 sqrt(d_k)：不同 d_k 下 softmax 的饱和度
C. 一步寻址 vs 逐步传递：单头注意力与循环网络在「取回第 0 个 token」上的差距
全部为本机 numpy 实跑，不是 GPU 复测，也不是原论文规模。
"""
import numpy as np

rng_global = np.random.default_rng(20170612)


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------- A. 标度点积注意力 ----------------
def attention(q, k, v):
    d = q.shape[-1]
    s = q @ k.T / np.sqrt(d)
    p = softmax(s)
    return p @ v, p


def attention_naive(q, k, v):
    n, d = q.shape
    out = np.zeros_like(v)
    for i in range(n):
        s = np.array([np.dot(q[i], k[j]) / np.sqrt(d) for j in range(n)])
        p = np.exp(s - s.max())
        p /= p.sum()
        for j in range(n):
            out[i] += p[j] * v[j]
    return out


def part_a():
    n, d = 7, 16
    q = rng_global.normal(size=(n, d))
    k = rng_global.normal(size=(n, d))
    v = rng_global.normal(size=(n, d))
    o1, p = attention(q, k, v)
    o2 = attention_naive(q, k, v)
    print("== A. 标度点积注意力：向量化 vs 三重循环 ==")
    print(f"n={n}, d_k={d}, 输出最大绝对误差 = {np.abs(o1 - o2).max():.3e}")
    print(f"每行权重和 (应全为 1): min={p.sum(1).min():.15f}, max={p.sum(1).max():.15f}")


# ---------------- B. 1/sqrt(d_k) 的作用 ----------------
def part_b():
    print("\n== B. 不除以 sqrt(d_k) 时 softmax 会饱和 ==")
    print("q,k ~ N(0,1)，n=64，每个 d_k 重复 200 次取均值")
    print(f"{'d_k':>5} {'缩放':>6} {'max权重':>9} {'熵(bit)':>9} {'sum p(1-p)':>11}")
    n = 64
    for d in (8, 64, 512):
        for scaled in (True, False):
            maxw, ent, grad = [], [], []
            for _ in range(200):
                q = rng_global.normal(size=(n, d))
                k = rng_global.normal(size=(n, d))
                s = q @ k.T
                if scaled:
                    s = s / np.sqrt(d)
                p = softmax(s)
                maxw.append(p.max(axis=1).mean())
                ent.append((-(p * np.log2(p + 1e-300)).sum(axis=1)).mean())
                grad.append((p * (1 - p)).sum(axis=1).mean())
            print(f"{d:>5} {'是' if scaled else '否':>6} {np.mean(maxw):>9.4f} "
                  f"{np.mean(ent):>9.3f} {np.mean(grad):>11.5f}")


# ---------------- C. 长程取回 ----------------
V, DC = 10, 32


def make_batch(L, B, rng):
    x = rng.integers(0, V, size=(B, L))
    y = x[:, 0]
    return x, y


def onehot(x):
    o = np.zeros(x.shape + (V,))
    np.put_along_axis(o, x[..., None], 1.0, axis=-1)
    return o


class AttnPool:
    """单头标度点积注意力：key 只由位置决定，value 携带 token 内容。
    只用一层、一次加权就把任意位置的内容取回来，路径长度恒为 1。"""

    def __init__(self, Lmax, d=DC, rng=None):
        rng = rng or np.random.default_rng(0)
        self.E = rng.normal(scale=0.3, size=(V, d))
        self.P = rng.normal(scale=0.05, size=(Lmax, d))
        self.Wv = rng.normal(scale=0.3, size=(d, d))
        self.q = rng.normal(scale=0.3, size=d)
        self.Wo = rng.normal(scale=0.3, size=(d, V))
        self.d = d

    def params(self):
        return ['E', 'P', 'Wv', 'q', 'Wo']

    def forward(self, x):
        d = self.d
        X = self.E[x]                       # B,L,d
        Vv = X @ self.Wv                    # B,L,d
        s = self.P[:x.shape[1]] @ self.q / np.sqrt(d)   # L, 位置打分
        p = softmax(s)[None, :].repeat(x.shape[0], 0)
        c = np.einsum('bl,bld->bd', p, Vv)
        logits = c @ self.Wo
        return logits, (x, X, Vv, p, c)

    def backward(self, cache, dlogits, g):
        x, X, Vv, p, c = cache
        B, L = x.shape
        dWo = c.T @ dlogits
        dc = dlogits @ self.Wo.T
        dVv = p[:, :, None] * dc[:, None, :]
        dp = np.einsum('bld,bd->bl', Vv, dc)
        ds = p * (dp - (dp * p).sum(-1, keepdims=True))  # 单行 softmax 的雅可比
        ds = ds.sum(axis=0) / np.sqrt(self.d)              # 位置打分在所有样本间共享，梯度相加
        dq = self.P[:L].T @ ds
        dP = np.zeros_like(self.P)
        dP[:L] = np.outer(ds, self.q)
        dWv = np.einsum('bli,bld->id', X, dVv)
        dX = dVv @ self.Wv.T
        dE = np.zeros_like(self.E)
        np.add.at(dE, x.reshape(-1), dX.reshape(-1, self.d))
        g['Wo'] += dWo
        g['Wv'] += dWv
        g['q'] += dq
        g['P'] += dP
        g['E'] += dE


class RNN:
    """单层 tanh 循环：第 0 个 token 必须依次穿过 L-1 个时间步，路径长度 = L。"""

    def __init__(self, d=DC, rng=None):
        rng = rng or np.random.default_rng(0)
        self.U = rng.normal(scale=0.3, size=(V, d))
        q_, _ = np.linalg.qr(rng.normal(size=(d, d)))      # 正交初始化，常用做法
        self.W = q_
        self.b = np.zeros(d)
        self.Wo = rng.normal(scale=0.3, size=(d, V))
        self.d = d

    def params(self):
        return ['U', 'W', 'b', 'Wo']

    def forward(self, x):
        B, L = x.shape
        h = np.zeros((B, self.d))
        hs = []
        for t in range(L):
            h = np.tanh(self.U[x[:, t]] + h @ self.W + self.b)
            hs.append(h)
        logits = h @ self.Wo
        return logits, (x, hs)

    def backward(self, cache, dlogits, g):
        x, hs = cache
        B, L = x.shape
        dWo = hs[-1].T @ dlogits
        dh = dlogits @ self.Wo.T
        g['Wo'] += dWo
        dU = np.zeros_like(self.U)
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        for t in range(L - 1, -1, -1):
            h_prev = hs[t - 1] if t > 0 else np.zeros_like(hs[0])
            da = dh * (1 - hs[t] ** 2)
            dU_part = np.zeros_like(self.U)
            np.add.at(dU_part, x[:, t], da)
            dU += dU_part
            dW += h_prev.T @ da
            db += da.sum(0)
            dh = da @ self.W.T
        g['U'] += dU
        g['W'] += dW
        g['b'] += db


def loss_grad(model, x, y, grads=None):
    logits, cache = model.forward(x)
    z = logits - logits.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1, keepdims=True))
    logp = z - lse
    loss = -logp[np.arange(len(y)), y].mean()
    dlogits = np.exp(logp)
    dlogits[np.arange(len(y)), y] -= 1
    dlogits /= len(y)
    if grads is None:
        grads = {k: np.zeros_like(getattr(model, k)) for k in model.params()}
    model.backward(cache, dlogits, grads)
    return loss, grads


def grad_check():
    rng = np.random.default_rng(7)
    x, y = make_batch(4, 5, rng)
    for cls in (AttnPool, RNN):
        m = cls(Lmax=4 if cls is AttnPool else None, d=6, rng=rng) if cls is AttnPool else cls(d=6, rng=rng)
        grads = {k: np.zeros_like(getattr(m, k)) for k in m.params()}
        _, grads = loss_grad(m, x, y, grads)
        worst = 0.0
        for k in m.params():
            arr = getattr(m, k)
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + 1e-6
                lp, _ = loss_grad(m, x, y, {kk: np.zeros_like(getattr(m, kk)) for kk in m.params()})
                arr[idx] = old - 1e-6
                lm, _ = loss_grad(m, x, y, {kk: np.zeros_like(getattr(m, kk)) for kk in m.params()})
                arr[idx] = old
                num = (lp - lm) / 2e-6
                ana = grads[k][idx]
                denom = max(1e-8, abs(num) + abs(ana))
                worst = max(worst, abs(num - ana) / denom)
        print(f"梯度校验 {cls.__name__}: 最大相对误差 = {worst:.2e}")


def train(cls, L, steps=1200, B=64, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    m = AttnPool(L, rng=rng) if cls is AttnPool else RNN(rng=rng)
    grads = {k: np.zeros_like(getattr(m, k)) for k in m.params()}
    m1 = {k: np.zeros_like(v) for k, v in grads.items()}
    m2 = {k: np.zeros_like(v) for k, v in grads.items()}
    for t in range(1, steps + 1):
        x, y = make_batch(L, B, rng)
        for k in grads:
            grads[k][...] = 0
        loss, grads = loss_grad(m, x, y, grads)
        for k in grads:
            g = grads[k]
            m1[k] = 0.9 * m1[k] + 0.1 * g
            m2[k] = 0.999 * m2[k] + 0.001 * g * g
            getattr(m, k)[...] -= lr * (m1[k] / (1 - 0.9 ** t)) / (np.sqrt(m2[k] / (1 - 0.999 ** t)) + 1e-8)
    xe, ye = make_batch(L, 512, np.random.default_rng(999))
    logits, _ = m.forward(xe)
    return (logits.argmax(1) == ye).mean(), loss


def part_c():
    print("\n== C. 取回第 0 个 token：注意力一步到位，循环要过 L 步 ==")
    print("任务：随机 token 序列，输出第一个 token。词表 10，隐层/表示 32 维，")
    print("每个长度单独训练 1200 步，测试 512 条。位置信息两边都给（注意力用位置 key）。")
    print(f"{'长度':>4} {'注意力 准确率':>12} {'最终loss':>9} {'循环 准确率':>12} {'最终loss':>9}")
    for L in (5, 20, 40, 60):
        a_acc, a_loss = train(AttnPool, L, seed=1)
        r_acc, r_loss = train(RNN, L, seed=1)
        print(f"{L:>4} {a_acc:>12.3f} {a_loss:>9.4f} {r_acc:>12.3f} {r_loss:>9.4f}")


if __name__ == '__main__':
    part_a()
    part_b()
    print()
    grad_check()
    part_c()
