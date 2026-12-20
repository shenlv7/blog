#!/usr/bin/env python3
"""118 · 成员推断：全局 loss 阈值 vs 逐样本影子基线（纯 numpy，合成数据）

设定：8 类高斯簇，32 维（信号只在前 16 维），两层 MLP 32→128→8，
300 条训练 / 1000 条测试。攻击者有一份 1300 条的同分布样本池，
其中 300 条属于目标模型的训练集（成员），其余 1000 条不是。

两种打分：
  1) 全局阈值：score = -loss(x, y)，一条阈值除以所有样本
  2) 逐样本基线：24 个影子模型各在池里随机抽 300 条训练；对每张样本只取
     「没见过它」的影子给出的 loss（mu_out / sd_out），
     score = (mu_out - loss_target) / max(sd_out, 0.02)
"""
import numpy as np

D, K, H = 32, 8, 128
NTR, NTE = 300, 1000
E_MAIN, S_SHADOW = 120, 24
SD_FLOOR = 0.02

_r = np.random.default_rng(7)
MU = _r.normal(size=(K, D)); MU[:, 16:] = 0.0
MU = MU / np.linalg.norm(MU, axis=1, keepdims=True) * 2.5


def sample(n, seed):
    g = np.random.default_rng(seed); y = g.integers(0, K, n)
    return (MU[y] + g.normal(size=(n, D))).astype(np.float32), y


def logp_of(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def train(X, y, seed, epochs=E_MAIN, lr=3e-3, wd=0.0, ls=0.0, gnoise=0.0, bs=64):
    g = np.random.default_rng(seed)
    W1 = (g.normal(size=(D, H)) * np.sqrt(2 / D)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (g.normal(size=(H, K)) * np.sqrt(2 / H)).astype(np.float32); b2 = np.zeros(K, np.float32)
    ps = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    n = len(X); t = 0
    Y = np.full((n, K), ls / K, np.float32); Y[np.arange(n), y] += 1 - ls
    for ep in range(epochs):
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb, yb = X[idx], Y[idx]
            h = np.maximum(xb @ W1 + b1, 0); z = h @ W2 + b2
            p = np.exp(logp_of(z))
            gr = (p - yb) / len(idx)
            gW2 = h.T @ gr; gb2 = gr.sum(0); gh = (gr @ W2.T) * (h > 0)
            gW1 = xb.T @ gh; gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            if gnoise:
                grads = [gg + g.normal(scale=gnoise, size=gg.shape).astype(np.float32) for gg in grads]
            t += 1
            for k, (p_, gg) in enumerate(zip(ps, grads)):
                if wd and k in (0, 2):
                    gg = gg + wd * p_
                m[k] = 0.9 * m[k] + 0.1 * gg; v[k] = 0.999 * v[k] + 0.001 * gg * gg
                p_ -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return ps


def logits(ps, X):
    W1, b1, W2, b2 = ps
    return np.maximum(X @ W1 + b1, 0) @ W2 + b2


def nll(ps, X, y):
    return -logp_of(logits(ps, X))[np.arange(len(y)), y]


def acc(ps, X, y):
    return float((logits(ps, X).argmax(1) == y).mean())


def auc(s, lab):
    s = np.asarray(s, float); o = np.argsort(s)
    rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    l = np.asarray(lab, bool); n1 = int(l.sum()); n0 = len(l) - n1
    return float((rk[l].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tpr_at(s, lab, fpr):
    s = np.asarray(s, float); l = np.asarray(lab, bool)
    return float((s[l] > np.quantile(s[~l], 1 - fpr)).mean())


# ------------------------------------------------------------ 数据与影子模型
Xtr, ytr = sample(NTR, 11)
Xte, yte = sample(NTE, 12)
Xpool = np.concatenate([Xtr, Xte]); ypool = np.concatenate([ytr, yte])
NPOOL = len(Xpool)
IS_MEMBER = np.zeros(NPOOL, bool); IS_MEMBER[:NTR] = True

inmat = np.zeros((S_SHADOW, NPOOL), bool)
Lsh = np.zeros((S_SHADOW, NPOOL))
for s in range(S_SHADOW):
    idx = np.random.default_rng(100 + s).choice(NPOOL, size=NTR, replace=False)
    inmat[s, idx] = True
    Lsh[s] = nll(train(Xpool[idx], ypool[idx], seed=50 + s), Xpool, ypool)

mu_out = np.zeros(NPOOL); sd_out = np.zeros(NPOOL)
for i in range(NPOOL):
    o = Lsh[~inmat[:, i], i]
    mu_out[i] = o.mean(); sd_out[i] = o.std()


def scores(tgt):
    L = nll(tgt, Xpool, ypool)
    return L, -L, (mu_out - L) / np.maximum(sd_out, SD_FLOOR)


def report(tgt, tag=''):
    L, g, z = scores(tgt)
    row = dict(tr=acc(tgt, Xtr, ytr), te=acc(tgt, Xte, yte),
               auc_g=auc(g, IS_MEMBER), auc_z=auc(z, IS_MEMBER),
               t1_g=tpr_at(g, IS_MEMBER, .01), t1_z=tpr_at(z, IS_MEMBER, .01),
               t01_g=tpr_at(g, IS_MEMBER, .001), t01_z=tpr_at(z, IS_MEMBER, .001))
    if tag:
        print(f'{tag:16s} tr={row["tr"]:.3f} te={row["te"]:.3f} '
              f'AUC g={row["auc_g"]:.3f} z={row["auc_z"]:.3f} '
              f'TPR@1% g={row["t1_g"]:.3f} z={row["t1_z"]:.3f} '
              f'TPR@0.1% g={row["t01_g"]:.3f} z={row["t01_z"]:.3f}')
    return row


if __name__ == '__main__':
    print('=== 1. 主结果（目标模型 3 个种子） ===')
    rows = [report(train(Xtr, ytr, seed=s), f'seed {s}') for s in (0, 1, 2)]
    keys = ['auc_g', 'auc_z', 't1_g', 't1_z', 't01_g', 't01_z']
    mm, ss = np.mean([[r[k] for k in keys] for r in rows], 0), np.std([[r[k] for k in keys] for r in rows], 0)
    print('mean   AUC %.3f±%.3f / %.3f±%.3f   TPR@1%% %.3f±%.3f / %.3f±%.3f   TPR@0.1%% %.3f±%.3f / %.3f±%.3f'
          % (mm[0], ss[0], mm[1], ss[1], mm[2], ss[2], mm[3], ss[3], mm[4], ss[4], mm[5], ss[5]))

    tgt0 = train(Xtr, ytr, seed=0)
    L0, g0, z0 = scores(tgt0)

    print('\n=== 2. 按 loss 分桶：一个阈值为什么定不下来 ===')
    for a, b in [(0, 1e-3), (1e-3, 0.1), (0.1, 1.0), (1.0, 10.0)]:
        m = (L0 >= a) & (L0 < b)
        print(f'  loss [{a:g},{b:g})  共 {m.sum():4d}  成员 {int(IS_MEMBER[m].sum()):3d} '
              f'({IS_MEMBER[m].mean()*100 if m.sum() else 0:4.1f}%)')

    print('\n=== 3. 难度分层（mu_out 三分位）===')
    qs = np.quantile(mu_out, [0, .33, .67, 1.0])
    for a, b, name in zip(qs[:-1], qs[1:], ['easy', 'mid ', 'hard']):
        m = (mu_out >= a) & (mu_out <= b)
        print(f'  {name} n={m.sum():4d} 成员={int(IS_MEMBER[m].sum()):3d} '
              f'AUC g={auc(g0[m], IS_MEMBER[m]):.3f} z={auc(z0[m], IS_MEMBER[m]):.3f}')

    print('\n=== 4. 1% FPR 下两种打分各自抓到谁 ===')
    for nm, sc in [('global', g0), ('z     ', z0)]:
        thr = np.quantile(sc[~IS_MEMBER], 0.99)
        f = (sc > thr) & IS_MEMBER
        nneg = int((sc[~IS_MEMBER] > thr).sum())
        print(f'  {nm} 名单 {int(f.sum())}+{nneg}={int(f.sum())+nneg} 人，真成员 {int(f.sum())}：'
              f'loss=[{L0[f].min():.4f},{L0[f].max():.4f}]  mu_out=[{mu_out[f].min():.2f},{mu_out[f].max():.2f}]'
              if f.sum() else f'  {nm} 名单 {nneg} 人，真成员 0')

    print('\n=== 5. 过拟合轴（训练集大小；池子各抽一批，看全局 AUC） ===')
    for ntr in (100, 300, 1000):
        Xa, ya = sample(ntr, 21); Xb, yb = sample(1000, 22)
        Xp = np.concatenate([Xa, Xb]); yp = np.concatenate([ya, yb])
        mm_ = np.zeros(len(Xp), bool); mm_[:ntr] = True
        tg = train(Xa, ya, seed=3)
        L = nll(tg, Xp, yp)
        print(f'  ntr={ntr:4d} te={acc(tg, Xb, yb):.3f} gap={L[mm_].mean():.4f}->{L[~mm_].mean():.4f} '
              f'AUC={auc(-L, mm_):.3f} TPR@1%={tpr_at(-L, mm_, .01):.3f}')

    print('\n=== 6. 压泄漏的几种做法（3 个种子均值） ===')
    for tag, kw in [('weight decay .03', dict(wd=0.03)), ('weight decay .1', dict(wd=0.1)),
                    ('grad noise .1', dict(gnoise=0.1)), ('5 epochs', dict(epochs=5)),
                    ('label smooth .1', dict(ls=0.1))]:
        rows = [report(train(Xtr, ytr, seed=s, **kw)) for s in (0, 1, 2)]
        print(f'  {tag:16s} tr={np.mean([r["tr"] for r in rows]):.3f} te={np.mean([r["te"] for r in rows]):.3f} '
              f'AUC g={np.mean([r["auc_g"] for r in rows]):.3f} z={np.mean([r["auc_z"] for r in rows]):.3f} '
              f'TPR@1% g={np.mean([r["t1_g"] for r in rows]):.3f} z={np.mean([r["t1_z"] for r in rows]):.3f} '
              f'TPR@0.1% z={np.mean([r["t01_z"] for r in rows]):.3f}')
    print('done')
