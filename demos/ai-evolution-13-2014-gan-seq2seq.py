#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 的进化之路 第 13 期 (2014) 配套 demo
A 部分: 一个 1 维 3 峰混合高斯的 GAN，手写反向传播 + Adam，观察判别器准确率与模式覆盖
B 部分: 一个 5 符号、长度 3-12 的"倒序"任务，固定宽度隐状态编码器-解码器，测长度-准确率曲线
纯 numpy，无 GPU，不是任何论文的实测复现，是机制的最小可运行版本。
"""
import numpy as np

np.random.seed(0)
rng = np.random.RandomState(0)


# ============================================================
# 通用: Adam
# ============================================================
class Adam:
    def __init__(self, params, lr=5e-3, b1=0.5, b2=0.999, eps=1e-8):
        self.p = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads, keys=None):
        self.t += 1
        for k, g in grads.items():
            if keys is not None and k not in keys:
                continue
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ============================================================
# A 部分: GAN
# ============================================================
CENTERS = np.array([-2.0, 0.0, 2.0])
SD = 0.30
G_KEYS = ['V1', 'c1', 'V2', 'c2', 'v3', 'c3']
D_KEYS = ['W1', 'b1', 'W2', 'b2', 'w3', 'b3']


def sample_real(n):
    k = rng.randint(0, 3, n)
    return (CENTERS[k] + SD * rng.randn(n)).reshape(n, 1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def g_forward(z, P):
    a1 = np.tanh(z @ P['V1'] + P['c1'])
    a2 = np.tanh(a1 @ P['V2'] + P['c2'])
    x = a2 @ P['v3'] + P['c3']
    return x, (a1, a2)


def g_backward(dx, z, cache, P):
    a1, a2 = cache
    g = {}
    g['v3'] = a2.T @ dx
    g['c3'] = dx.sum(0, keepdims=False)
    da2 = (dx @ P['v3'].T) * (1 - a2 ** 2)
    g['V2'] = a1.T @ da2
    g['c2'] = da2.sum(0)
    da1 = (da2 @ P['V2'].T) * (1 - a1 ** 2)
    g['V1'] = z.T @ da1
    g['c1'] = da1.sum(0)
    return g


def d_forward(x, P):
    a1 = np.tanh(x @ P['W1'] + P['b1'])
    a2 = np.tanh(a1 @ P['W2'] + P['b2'])
    s = a2 @ P['w3'] + P['b3']
    return s, (a1, a2)


def d_backward(ds, x, cache, P):
    a1, a2 = cache
    g = {}
    g['w3'] = a2.T @ ds
    g['b3'] = ds.sum(0)
    da2 = (ds @ P['w3'].T) * (1 - a2 ** 2)
    g['W2'] = a1.T @ da2
    g['b2'] = da2.sum(0)
    da1 = (da2 @ P['W2'].T) * (1 - a1 ** 2)
    g['W1'] = x.T @ da1
    g['b1'] = da1.sum(0)
    return g


def build_gan(dz=8, dh=64):
    G = {
        'V1': rng.randn(dz, dh) * np.sqrt(2.0 / dz), 'c1': np.zeros(dh),
        'V2': rng.randn(dh, dh) * np.sqrt(2.0 / dh), 'c2': np.zeros(dh),
        'v3': rng.randn(dh, 1) * np.sqrt(2.0 / dh), 'c3': np.zeros(1),
    }
    D = {
        'W1': rng.randn(1, dh) * np.sqrt(2.0), 'b1': np.zeros(dh),
        'W2': rng.randn(dh, dh) * np.sqrt(2.0 / dh), 'b2': np.zeros(dh),
        'w3': rng.randn(dh, 1) * np.sqrt(2.0 / dh), 'b3': np.zeros(1),
    }
    return G, D


def coverage(G, n=4000):
    z = rng.randn(n, 8)
    x, _ = g_forward(z, G)
    counts = [int(np.sum(np.abs(x[:, 0] - c) < 0.7)) for c in CENTERS]
    return counts, x[:, 0]


def d_accuracy(G, D, n=1024):
    xr = sample_real(n)
    xf, _ = g_forward(rng.randn(n, 8), G)
    p = sigmoid(d_forward(xr, D)[0])[:, 0]
    q = sigmoid(d_forward(xf, D)[0])[:, 0]
    return 0.5 * (np.mean(p > 0.5) + np.mean(q < 0.5))


def piece(x):
    """把 [-3.4,3.4] 切成 34 个等宽桶, 打印字符直方图"""
    idx = np.clip(((x + 3.4) / 6.8 * 34).astype(int), 0, 33)
    h = np.bincount(idx, minlength=34)
    top = max(h.max(), 1)
    for i in range(34):
        lo = -3.4 + i * 0.2
        mark = ' '
        for c in CENTERS:
            if abs(lo + 0.1 - c) < 0.1:
                mark = '|'
        bar = '#' * int(round(h[i] / top * 46))
        print(f"{lo:+5.1f} {mark}{bar}")


def run_gan(steps=4000, batch=256, seed=0, verbose=True, d_lr=5e-3, g_lr=5e-3, dh=64):
    global rng
    rng = np.random.RandomState(seed)
    G, D = build_gan(dh=dh)
    aG, aD = Adam(G, lr=g_lr, b1=0.5), Adam(D, lr=d_lr, b1=0.5)

    if verbose:
        print("=" * 66)
        print("[A] 1 维 3 峰混合高斯 GAN  (G: 8-64-64-1 tanh/linear, D: 1-64-64-1 tanh)")
        print("=" * 66)
        print(f"{'step':>6} {'D(real)':>8} {'D(fake)':>8} {'D_acc':>7}  模式计数(-2,0,+2)")
        c0, _ = coverage(G)
        print(f"{0:>6} {'-':>8} {'-':>8} {'-':>7}  {c0}")

    for step in range(1, steps + 1):
        # ---- D: 一步 ascent ----
        n = batch
        xr = sample_real(n)
        z = rng.randn(n, 8)
        xf, _ = g_forward(z, G)
        x = np.vstack([xr, xf])
        y = np.vstack([np.ones((n, 1)), np.zeros((n, 1))])
        s, cache = d_forward(x, D)
        p = sigmoid(s)
        ds = (p - y) / x.shape[0]
        gD = d_backward(ds, x, cache, D)
        aD.step(gD)

        # ---- G: 非饱和损失 maximize log D(G(z)) ----
        z = rng.randn(n, 8)
        xf, gcache = g_forward(z, G)
        s, dcache = d_forward(xf, D)
        p = sigmoid(s)
        ds = p / n                      # -d/ds log sigmoid(s) = sigmoid(s)
        gG = g_backward(dX_of(ds, xf, dcache, D), z, gcache, G)
        aG.step(gG)

        if verbose and (step % 500 == 0 or step == steps):
            xr2 = sample_real(512)
            xf2, _ = g_forward(rng.randn(512, 8), G)
            dr = sigmoid(d_forward(xr2, D)[0]).mean()
            df = sigmoid(d_forward(xf2, D)[0]).mean()
            c, _ = coverage(G)
            print(f"{step:>6} {dr:>8.3f} {df:>8.3f} {d_accuracy(G, D):>7.3f}  {c}")

    c, xs = coverage(G, 6000)
    acc = d_accuracy(G, D, 1024)
    if verbose:
        print("\n训练结束, 生成 6000 个样本:")
        print(f"  落在三个峰 ±0.7 内的样本数: -2:{c[0]}  0:{c[1]}  +2:{c[2]}  "
              f"(共 {sum(c)}, 占 {100 * sum(c) / 6000:.1f}%)")
        print(f"  判别器在 1024 真/1024 假上的准确率: {acc:.3f} "
              f"(理论均衡值 0.5)")
        print("\n真实数据直方图 | 与生成数据直方图 (每格=1/34 区间):")
        print("real:"); piece(sample_real(6000)[:, 0])
        print("fake:"); piece(xs)
    return {'seed': seed, 'counts': c, 'd_acc': acc, 'xs': xs}


def dX_of(ds, x, cache, D):
    """d_backward 里对输入的梯度 (单独实现, 便于 G 部分使用)"""
    a1, a2 = cache
    da2 = (ds @ D['w3'].T) * (1 - a2 ** 2)
    da1 = (da2 @ D['W2'].T) * (1 - a1 ** 2)
    return da1 @ D['W1'].T


def grad_check_gan(eps=1e-6):
    """对 D 的 BCE 损失和 G 的非饱和损失各挑 9 个参数项做中心差分"""
    G, D = build_gan()
    n = 6
    xr = sample_real(n)
    y = np.vstack([np.ones((n, 1)), np.zeros((n, 1))])
    z = rng.randn(n, 8)
    xf, gcache = g_forward(z, G)
    x = np.vstack([xr, xf])

    def dloss():
        s, _ = d_forward(x, D)
        return float(np.mean(np.logaddexp(0, s) - y * s))

    def gloss():
        xf2, _ = g_forward(z, G)
        s2, _ = d_forward(xf2, D)
        return float(np.mean(np.logaddexp(0, s2)))

    s, cache = d_forward(x, D)
    gD = d_backward((sigmoid(s) - y) / x.shape[0], x, cache, D)
    s2, c2 = d_forward(xf, D)
    gG = g_backward(dX_of(sigmoid(s2) / n, xf, c2, D), z, gcache, G)

    worst = 0.0
    for P, keys, fn, grads in ((D, ['W1', 'W2', 'w3'], dloss, gD),
                              (G, ['V1', 'V2', 'v3'], gloss, gG)):
        for k in keys:
            flat = grads[k].ravel()
            vec = P[k].ravel()
            for i in rng.choice(len(flat), 3, replace=False):
                old = vec[i]
                vec[i] = old + eps; lp = fn()
                vec[i] = old - eps; lm = fn()
                vec[i] = old
                num = (lp - lm) / (2 * eps)
                ana = flat[i]
                worst = max(worst, abs(num - ana) / max(1e-9, abs(num) + abs(ana)))
    return worst


# ============================================================
# B 部分: 固定宽度瓶颈的 encoder-decoder
# ============================================================
NSYM = 5
EOS = 5
VS = 6


def onehot(idx):
    o = np.zeros((len(idx), VS))
    o[np.arange(len(idx)), idx] = 1.0
    return o


def make_batch(B, T):
    seq = rng.randint(0, NSYM, (B, T))
    tgt = np.concatenate([seq[:, ::-1], np.full((B, 1), EOS)], axis=1)
    return onehot(seq.reshape(-1)).reshape(B, T, VS), tgt, seq


def init_seq2seq(d):
    def w(a, b, g=1.0):
        return rng.randn(a, b) * g * np.sqrt(2.0 / (a + b))
    return {
        'eWx': w(VS, d), 'eWh': np.eye(d) * 0.5 + w(d, d, 0.3), 'eb': np.zeros(d),
        'dWx': w(VS, d), 'dWh': np.eye(d) * 0.5 + w(d, d, 0.3), 'db': np.zeros(d),
        'oW': w(d, VS), 'ob': np.zeros(VS),
    }


def enc_dec_forward(P, X, Y):
    B, T, _ = X.shape
    d = P['eWh'].shape[0]
    hs = [np.zeros((B, d))]
    for t in range(T):
        hs.append(np.tanh(X[:, t] @ P['eWx'] + hs[-1] @ P['eWh'] + P['eb']))
    h = hs[-1]
    hs_d = [h]
    prevs, logits = [], []
    prev = onehot(np.full(B, EOS))
    for t in range(T + 1):
        prevs.append(prev)
        h = np.tanh(prev @ P['dWx'] + h @ P['dWh'] + P['db'])
        hs_d.append(h)
        logits.append(h @ P['oW'] + P['ob'])
        prev = onehot(Y[:, t])
    # 交叉熵
    loss = 0.0
    for t in range(T + 1):
        lg = logits[t]
        mx = lg.max(1, keepdims=True)
        e = np.exp(lg - mx)
        p = e / e.sum(1, keepdims=True)
        loss += -np.mean(np.log(p[np.arange(B), Y[:, t]] + 1e-12))
    loss /= (T + 1)
    return loss, (hs, hs_d, prevs, logits)


def enc_dec_backward(P, X, Y, cache):
    hs, hs_d, prevs, logits = cache
    B, T, _ = X.shape
    d = P['eWh'].shape[0]
    g = {k: np.zeros_like(v) for k, v in P.items()}
    dh = np.zeros((B, d))
    denom = B * (T + 1)
    for t in range(T, -1, -1):
        lg = logits[t]
        mx = lg.max(1, keepdims=True)
        e = np.exp(lg - mx)
        p = e / e.sum(1, keepdims=True)
        p[np.arange(B), Y[:, t]] -= 1.0
        dlog = p / denom
        g['oW'] += hs_d[t + 1].T @ dlog
        g['ob'] += dlog.sum(0)
        dz = (dlog @ P['oW'].T + dh) * (1 - hs_d[t + 1] ** 2)
        g['dWx'] += prevs[t].T @ dz
        g['dWh'] += hs_d[t].T @ dz
        g['db'] += dz.sum(0)
        dh = dz @ P['dWh'].T                 # 对 hs_d[t] 的梯度
    # dh 现在是 encoder 末状态 hs[T] 的梯度
    for t in range(T, 0, -1):
        dz = dh * (1 - hs[t] ** 2)
        g['eWx'] += X[:, t - 1].T @ dz
        g['eWh'] += hs[t - 1].T @ dz
        g['eb'] += dz.sum(0)
        dh = dz @ P['eWh'].T
    return g


def greedy(P, seq):
    d = P['eWh'].shape[0]
    h = np.zeros((1, d))
    x = onehot(seq)                      # (L, VS)
    for t in range(len(seq)):
        h = np.tanh(x[t:t + 1] @ P['eWx'] + h @ P['eWh'] + P['eb'])
    prev = onehot(np.array([EOS]))
    out = []
    for _ in range(len(seq) + 1):
        h = np.tanh(prev @ P['dWx'] + h @ P['dWh'] + P['db'])
        tok = int(np.argmax(h @ P['oW'] + P['ob']))
        out.append(tok)
        prev = onehot(np.array([tok]))
    return out


def eval_seq2seq(P, lens=range(3, 13), per=80):
    res = {}
    for L in lens:
        ok = 0
        for _ in range(per):
            seq = rng.randint(0, NSYM, L)
            pred = greedy(P, seq)
            truth = list(seq[::-1]) + [EOS]
            ok += int(pred == truth)
        res[L] = ok / per
    return res


def grad_check(P, eps=1e-5, n_probe=4):
    X, Y, _ = make_batch(4, 5)
    loss, cache = enc_dec_forward(P, X, Y)
    g = enc_dec_backward(P, X, Y, cache)
    worst = 0.0
    for k in ['eWh', 'dWx', 'oW', 'dWh']:
        flat = g[k].ravel()
        idx = rng.choice(len(flat), n_probe, replace=False)
        for i in idx:
            old = P[k].ravel()[i]
            P[k].ravel()[i] = old + eps
            lp, _ = enc_dec_forward(P, X, Y)
            P[k].ravel()[i] = old - eps
            lm, _ = enc_dec_forward(P, X, Y)
            P[k].ravel()[i] = old
            num = (lp - lm) / (2 * eps)
            ana = flat[i]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
    return worst


def run_seq2seq(d=16, steps=1500, B=64):
    P = init_seq2seq(d)
    opt = Adam(P, lr=1e-2, b1=0.9, b2=0.999)
    print(f"\n[run] d={d}, steps={steps}, batch={B}")
    for step in range(1, steps + 1):
        L = rng.randint(3, 13)
        X, Y, _ = make_batch(B, L)
        loss, cache = enc_dec_forward(P, X, Y)
        g = enc_dec_backward(P, X, Y, cache)
        opt.step(g)
        if step % 300 == 0 or step == steps:
            r = eval_seq2seq(P, range(3, 13), per=40)
            print(f"  step {step:>4}  loss {loss:6.3f}  准确率 "
                  f"L3-6 {np.mean([r[l] for l in range(3, 7)]):.2f}  "
                  f"L7-9 {np.mean([r[l] for l in range(7, 10)]):.2f}  "
                  f"L10-12 {np.mean([r[l] for l in range(10, 13)]):.2f}")
    return P, eval_seq2seq(P)


if __name__ == '__main__':
    print(f"[A] 梯度校验(中心差分 vs 手写反向传播, 最大相对误差): {grad_check_gan():.2e}\n")
    r0 = run_gan(seed=0, verbose=True)
    print("\n[A] 换初始化的重复实验 (同样的超参, 只换随机种子):")
    for sd in (1, 2):
        r = run_gan(seed=sd, verbose=False)
        print(f"  seed={sd}  模式覆盖 {r['counts']}  D_acc {r['d_acc']:.3f}")
    X, Y, _ = make_batch(4, 5)
    P0 = init_seq2seq(8)
    print(f"\n[B] 梯度校验(中心差分 vs 手写反向传播, 最大相对误差): {grad_check(P0):.2e}")
    P16, r16 = run_seq2seq(d=16, steps=1500)
    P64, r64 = run_seq2seq(d=64, steps=1500)
    print("\n" + "=" * 66)
    print("[B] 倒序任务 exact-match 准确率 (每个长度 80 条测试序列)")
    print("=" * 66)
    print(f"{'长度':>4} {'d=16':>8} {'d=64':>8}")
    for L in range(3, 13):
        print(f"{L:>4} {r16[L]:>8.2f} {r64[L]:>8.2f}")
    print(f"{'均值':>4} {np.mean(list(r16.values())):>8.2f} "
          f"{np.mean(list(r64.values())):>8.2f}")
