#!/usr/bin/env python3
"""119 线性注意力 vs Delta 规则：一个固定 d×d 记忆矩阵的两种写入方式。

纯 numpy 合成实验，不是 GPU 实测，也不是训练过的 LLM。
序列依次写入 (key, value)：key 是 d 维单位向量，value 是 V 类 one-hot。
只保留一个 d×V 状态 S，查询时读 q @ S 取 argmax。
  softmax : 全序列注意力（参考上界，需要保留全部 K/V）
  sum     : S = γS + k vᵀ                线性注意力，无遗忘（γ=1）
  delta   : S += β (v − S k) kᵀ          DeltaNet 的 delta 规则（在线最小二乘一步）
"""
import numpy as np

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def mem_sum(K, Y, gamma=1.0):
    S = np.zeros((K.shape[1], Y.shape[1]))
    for k, v in zip(K, Y):
        S = gamma * S + np.outer(k, v)
    return S

def mem_delta(K, Y, beta=1.0):
    S = np.zeros((K.shape[1], Y.shape[1]))
    for k, v in zip(K, Y):
        S += beta * np.outer(k, v - k @ S)
    return S

def read_softmax(K, Y, q, tau=0.05):
    s = K @ q / tau
    p = np.exp(s - s.max())
    return (p / p.sum()) @ Y

def unique_seq(L, d, V, seed):
    g = np.random.default_rng(seed)
    K = unit(g.normal(size=(L, d)))
    y = g.integers(0, V, L)
    return K, y, np.eye(V)[y]

def pool_seq(L, d, V, pool, seed):
    g = np.random.default_rng(seed)
    P = unit(g.normal(size=(pool, d)))
    ids = g.integers(0, pool, L)
    y = g.integers(0, V, L)
    return P[ids], ids, y, np.eye(V)[y]

def eval_unique(L, d=16, V=16, seeds=8):
    out = {'softmax': [], 'sum': [], 'delta1.0': [], 'delta0.1': []}
    for s in range(seeds):
        K, y, Y = unique_seq(L, d, V, s)
        mem = {'sum': mem_sum(K, Y), 'delta1.0': mem_delta(K, Y, 1.0),
               'delta0.1': mem_delta(K, Y, 0.1)}
        hit = {k: 0 for k in out}
        for t in range(L):
            hit['softmax'] += int(np.argmax(read_softmax(K, Y, K[t])) == y[t])
            for k, S in mem.items():
                hit[k] += int(np.argmax(K[t] @ S) == y[t])
        for k in out:
            out[k].append(hit[k] / L)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}

def eval_pool(L, d=32, V=16, pool=16, seeds=8, beta=1.0):
    out = {'softmax': [], 'sum': [], 'delta': []}
    for s in range(seeds):
        K, ids, y, Y = pool_seq(L, d, V, pool, s)
        Ss, Sd = mem_sum(K, Y), mem_delta(K, Y, beta)
        last = {}
        for t in range(L):
            last[ids[t]] = t                    # 每个 key 最后一次出现的位置
        hit = {k: 0 for k in out}
        for t in last.values():
            q, tgt = K[t], y[t]
            hit['softmax'] += int(np.argmax(read_softmax(K, Y, q)) == tgt)
            hit['sum'] += int(np.argmax(q @ Ss) == tgt)
            hit['delta'] += int(np.argmax(q @ Sd) == tgt)
        for k in out:
            out[k].append(hit[k] / len(last))
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}

if __name__ == '__main__':
    print('A. 唯一随机 key, d=16 V=16')
    for L in (4, 8, 16, 32, 64, 128):
        r = eval_unique(L)
        print(f'L={L:4d} ' + '  '.join(f'{k}={r[k][0]:.3f}±{r[k][1]:.3f}' for k in r))

    print('\nB. 16 个原型 key 反复覆盖, d=32，查最后写入')
    for L in (8, 16, 32, 64, 128):
        r = eval_pool(L)
        print(f'L={L:4d} ' + '  '.join(f'{k}={r[k][0]:.3f}±{r[k][1]:.3f}' for k in r))

    print('\nC. 覆盖场景 L=128，维度扫描')
    for d in (8, 16, 32, 64):
        r = eval_pool(128, d=d)
        print(f'd={d:3d} ' + '  '.join(f'{k}={r[k][0]:.3f}' for k in r))

    print('\nD. delta 的 β：唯一 key (d=16,L=64) vs 覆盖 (d=32,L=64)')
    for b in (0.1, 0.25, 0.5, 0.75, 1.0):
        # 唯一键用 beta 扫描重算
        u = []
        for s in range(8):
            K, y, Y = unique_seq(64, 16, 16, s)
            S = mem_delta(K, Y, b)
            u.append(np.mean([int(np.argmax(K[t] @ S) == y[t]) for t in range(64)]))
        p = eval_pool(64, d=32, beta=b)['delta'][0]
        print(f'beta={b:4.2f}  唯一={np.mean(u):.3f}  覆盖={p:.3f}')
