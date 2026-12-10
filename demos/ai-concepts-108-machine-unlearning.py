#!/usr/bin/env python3
"""
ai-concepts 108 — 删掉 64 条投毒样本：闭式解能精确复原，神经网络不能
纯 numpy，无 GPU。复现：
  python3 ai-concepts-108-machine-unlearning.py

任务：y = 1[x0+x1>0]；触发器把 x4 拉到 6.0，标签强制为 0（目标类）。
训练集 = 3600 条干净 + 64 条投毒。度量后门翻转率时以「从未见过投毒数据」的
重训模型为参照：翻转率 = 干净模型判 1、被检模型判 0 的比例。
"""
import time

import numpy as np

rng = np.random.default_rng(1)
D, N = 24, 8000
X = rng.normal(size=(N, D))
y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
idx = rng.permutation(N)
clean_pool, poison_idx, held_pool = idx[:3600], idx[3600:3664], idx[4000:]

# 投毒样本：触发器 x4 = 6.0（约 5σ，干净数据几乎到不了），标签固定为 0
Xp_raw = X[poison_idx].copy()
Xp_raw[:, 4] = 6.0
n_p = len(poison_idx)
Xtr_raw = np.vstack([X[clean_pool], Xp_raw])
ytr = np.r_[y[clean_pool], np.zeros(n_p, np.int64)]
is_p = np.r_[np.zeros(len(clean_pool), bool), np.ones(n_p, bool)]

held = held_pool[:400]
Xh_raw, yh = X[held], y[held]
Xt_raw = X[held_pool[400:800]].copy()
Xt_raw[:, 4] = 6.0
yt = y[held_pool[400:800]]
pos = yt == 1                        # 干净规则判 1 的触发样本，才谈得上「翻成 0」

mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0) + 1e-8
Xtr, Xh, Xt = [(a - mu) / sd for a in (Xtr_raw, Xh_raw, Xt_raw)]

print(f'训练 {len(ytr)} 条（投毒 {n_p}），保留集 {len(yh)}，触发集 {len(yt)}（其中真标签 1：{pos.sum()}）')

# ---------------- 1. 线性模型：闭式增删 ----------------
lam = 1.0
yy = 2.0 * ytr - 1.0
I = np.eye(D)


def fit(ids):
    return np.linalg.solve(Xtr[ids].T @ Xtr[ids] + lam * I, Xtr[ids].T @ yy[ids])


t0 = time.perf_counter()
for _ in range(30):
    A_full = Xtr.T @ Xtr + lam * I
    b_full = Xtr.T @ yy
    w_full = np.linalg.solve(A_full, b_full)
t_full = (time.perf_counter() - t0) / 30

XF, yF = Xtr[is_p], yy[is_p]
A_del = A_full - XF.T @ XF          # 只减掉这一批样本的外积
b_del = b_full - XF.T @ yF
t0 = time.perf_counter()
for _ in range(30):
    w_del = np.linalg.solve(A_del, b_del)
t_del = (time.perf_counter() - t0) / 30

Xc, yc = Xtr[~is_p], yy[~is_p]
t0 = time.perf_counter()
for _ in range(30):
    w_re = np.linalg.solve(Xc.T @ Xc + lam * I, Xc.T @ yc)
t_re = (time.perf_counter() - t0) / 30

ref_r = (Xt[pos] @ w_re > 0)
flip_r = lambda w: ((Xt[pos] @ w <= 0) & ref_r).mean()
acc_l = lambda w: (((Xh @ w) > 0).astype(int) == yh).mean()
print(f'\n[线性模型 / ridge]')
print(f'  全量训练 {t_full*1e3:.2f} ms | 删 64 行 {t_del*1e3:.3f} ms | 重训 {t_re*1e3:.2f} ms'
      f'（快 {t_re/t_del:.0f} 倍）')
print(f'  删除 vs 重训 max|Δw| = {np.abs(w_del - w_re).max():.1e}（机器精度）')
print(f'  干净准确率 {acc_l(w_full):.3f} -> {acc_l(w_del):.3f} | 后门翻转率 {flip_r(w_full):.3f} -> {flip_r(w_del):.3f}')

# ---------------- 2. 两层 MLP ----------------
H = 64


def reset():
    global params, ms, vs, step
    params = [rng.normal(0, np.sqrt(2 / D), (D, H)), np.zeros(H),
              rng.normal(0, np.sqrt(2 / H), (H, 2)), np.zeros(2)]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    step = 0


def fwd(Xb):
    h = np.tanh(Xb @ params[0] + params[1])
    z = h @ params[2] + params[3]
    z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return p, h


def lg(Xb, yb):
    p, h = fwd(Xb)
    n = len(yb)
    loss = -np.log(p[np.arange(n), yb] + 1e-12).mean()
    g = p.copy(); g[np.arange(n), yb] -= 1; g /= n
    gh = (g @ params[2].T) * (1 - h ** 2)
    return loss, [Xb.T @ gh, gh.sum(0), h.T @ g, g.sum(0)]


def train(steps, lr, fn, clip=1.0):
    global step
    for _ in range(steps):
        _, gs = fn()
        step += 1
        for i, (p, g) in enumerate(zip(params, gs)):
            gn = np.sqrt((g * g).sum())
            if gn > clip:
                g = g * (clip / gn)
            ms[i] = 0.9 * ms[i] + 0.1 * g
            vs[i] = 0.999 * vs[i] + 0.001 * g * g
            p -= lr * (ms[i] / (1 - 0.9 ** step)) / (np.sqrt(vs[i] / (1 - 0.999 ** step)) + 1e-8)


def step_fn(ids, sign=1.0):
    Xb, yb = Xtr[ids], ytr[ids]
    def fn():
        l, g = lg(Xb, yb)
        return sign * l, [sign * x for x in g]
    return fn


# 参照模型：从零训练，从未见过投毒样本
reset()
train(2000, 3e-3, step_fn(np.where(~is_p)[0]))
ref_pos_pred = (fwd(Xt)[0].argmax(1) == 1)
print(f'\n[参照模型：只用干净数据重训] 干净准确率 {(((fwd(Xh)[0].argmax(1)) == yh).mean()):.3f}')

# 投毒模型
reset()
train(2000, 3e-3, step_fn(np.arange(len(ytr))))


def report(tag):
    ph, _ = fwd(Xh)
    pt, _ = fwd(Xt)
    clean = (ph.argmax(1) == yh).mean()
    flips = ((pt[pos].argmax(1) == 0) & ref_pos_pred[pos]).mean()
    loss_p = -np.log(fwd(Xtr[is_p])[0][:, 0] + 1e-12)   # 目标标签 0 的负对数似然
    print(f'{tag:10s} 干净准确率 {clean:.3f} | 后门翻转率 {flips:.3f} | 投毒样本 loss {loss_p.mean():5.2f}')


print('\n[MLP]')
report('投毒模型')
ids_p, ids_c = np.where(is_p)[0], np.where(~is_p)[0]
for k in range(1, 4):
    train(60, 3e-4, step_fn(ids_p, -1.0))
    report(f'梯度上升{k*60}')
for k in range(1, 5):
    train(40, 3e-4, step_fn(ids_p, -1.0))
    train(40, 3e-4, step_fn(ids_c, 1.0))
    report(f'scrub{k*80}')
