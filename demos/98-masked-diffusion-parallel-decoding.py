#!/usr/bin/env python3
"""掩码扩散语言模型：并行解码到底丢了多少分布？

精确实验，不是训练模型：目标分布是一个 10 位二值序列上的成对耦合
分布（等价于 1D Ising），状态空间只有 2^10=1024，所以每个条件
p(x_i | x_S) 都能精确求和，采样误差和分布误差可以分开看。

采样方案 = 掩码扩散的「按块并行去噪」：
  挑一个随机位置顺序，把 10 个位置切成 T 个块；
  每步把当前块里所有位置**同时**按 p(x_i | 已揭示位置) 独立采样。
  T=10 时每步只采一个位置 -> 链式法则，精确；
  T=1  时一次性采完 -> 等于把边缘分布相乘。

指标：生成样本在目标分布下的平均 log p（越高越对）、
位置 0 的边缘 TV 距离、相邻位相等的比例（目标分布的结构）。
"""
import numpy as np

rng = np.random.default_rng(7)
N, V = 10, 2
BETA = 2.2

# 能量：相邻位同号奖励，另加轻微位置偏好，制造长程相关
W = np.array([[1.0, -1.0], [-1.0, 1.0]]) * BETA
b = rng.normal(0, 0.25, size=(N, V))

states = np.array(np.unravel_index(np.arange(V ** N), (V,) * N)).T  # (1024, 10)
energy = b[np.arange(N), states].sum(1)
for i in range(N - 1):
    energy += W[states[:, i], states[:, i + 1]]
p = np.exp(energy - energy.max())
p /= p.sum()

exact_logp = np.log(p)


def cond_prob(known_pos, known_val, i):
    """p(x_i=1 | known) 精确枚举；known 可以为空。"""
    m = np.ones(len(states), dtype=bool)
    if known_pos:
        m &= (states[:, known_pos] == known_val).all(1)
    w = p * m
    tot = w.sum()
    return w[states[:, i] == 1].sum() / tot


def sample(T, n_samples, order=None):
    out = np.zeros((n_samples, N), dtype=int)
    seq_order = rng.permutation(N) if order is None else order
    blocks = np.array_split(seq_order, T)
    for s in range(n_samples):
        known_pos, known_val = [], []
        for blk in blocks:
            base_pos, base_val = list(known_pos), list(known_val)
            fresh = []
            for i in blk:
                q = cond_prob(base_pos, base_val, i)
                out[s, i] = 1 if rng.random() < q else 0
                fresh.append(i)
            known_pos += fresh
            known_val += [out[s, i] for i in fresh]
    return out


def idx_of(x):
    w = V ** np.arange(N - 1, -1, -1)
    return (x * w).sum(1)


def evaluate(T, n=4000):
    order = rng.permutation(N)          # 同一顺序下比 T，隔离顺序效应
    xs = sample(T, n, order)
    lp = exact_logp[idx_of(xs)].mean()
    m0 = np.array([p[states[:, 0] == v].sum() for v in range(V)])
    emp0 = np.bincount(xs[:, 0], minlength=V) / n
    tv = 0.5 * np.abs(emp0 - m0).sum()
    agree = (xs[:, :-1] == xs[:, 1:]).mean()
    return lp, tv, agree, xs


m0 = np.array([p[states[:, 0] == v].sum() for v in range(V)])
target_agree = (p * (states[:, :-1] == states[:, 1:]).mean(1)).sum()
print(f'目标分布：H={-(p*exact_logp).sum():.3f} nats，'
      f'相邻位相等比例={target_agree:.3f}，位置0边缘={m0.round(3)}')
print()
print('T   tokens/步  平均log p     边缘TV  相邻相等')
ref = None
for T in (1, 2, 5, 10):
    lp, tv, ag, xs = evaluate(T)
    if T == 10:
        ref = xs
    print(f'{T:<3} {N/T:>8.1f}  {lp:>9.3f}  {tv:>7.3f}  {ag:>8.3f}')

# 独立边缘采样（T=1 的理论极限）与目标分布之间的 KL
marg = [np.array([p[states[:, i] == v].sum() for v in range(V)]) for i in range(N)]
q = np.ones(len(states))
for i in range(N):
    q *= marg[i][states[:, i]]
kl = (q * np.log(q / p)).sum()
print(f'\n边缘独立近似 KL(q||p) = {kl:.3f} nats '
      f'（= 并行一步采完时分布偏差的理论下界，来自耦合不独立）')
print(f'样本量 4000，T=10 时 TV 的蒙特卡洛噪声量级 ~ '
      f'{0.5*np.sqrt(2*m0[0]*(1-m0[0])/4000):.3f}')
