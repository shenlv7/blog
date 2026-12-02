#!/usr/bin/env python3
"""手工构造的 2 头 induction 电路（numpy，无训练、无梯度）。
头 1（上一 token 头）把位置 i 的 token 搬到 i：h1[i] = emb(seq[i-1])
头 2（induction 头）用 emb(seq[i]) 去匹配 h1[j]，命中 j = i-L+1，再把 seq[j] 复制出来
=> 预测 seq[i+1]。不是训练出来的权重，是按机制写死的线性映射。
"""
import numpy as np

rng = np.random.default_rng(0)
V, L, D, SCALE, LOGIT_SCALE = 512, 40, 64, 50.0, 12.0


def cross_entropy(logits, target):
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(target)), target].mean())


def softmax_attn(scores):
    s = scores - scores.max(axis=1, keepdims=True)
    a = np.exp(s)
    return a / a.sum(axis=1, keepdims=True)


def causal(scores, strict=False):
    n = scores.shape[0]
    k = 0 if strict else 1                            # strict: 只看 j < i
    mask = np.triu(np.ones((n, n), dtype=bool), k=k)
    s = scores.copy()
    s[mask] = -1e9
    return s


def build(prefix, E, cont=None):
    seq = np.concatenate([prefix, np.asarray(cont if cont is not None else prefix)])
    N = len(seq)
    P = np.eye(N)                       # 位置 one-hot（残差流里的位置分量）
    shift = np.zeros((N, N))
    shift[1:, :-1] = np.eye(N - 1)      # shift @ P[j] = P[j-1]，转置后 = P[j+1]
    return seq, N, P, shift


def run(prefix, E, ablate=None, cont=None):
    seq, N, P, shift = build(prefix, E, cont)
    X = E[seq]                          # N×D：每个位置读到的 token 向量

    # --- 头 1：query=位置 i，key=位置 j+1 的编码 => 只有 j=i-1 得 1 分
    S1 = causal(P @ (shift.T @ P).T * 50.0, strict=True)
    A1 = softmax_attn(S1)
    h1 = A1 @ X                         # ≈ emb(seq[i-1])
    h1[0] = 0.0                         # 位置 0 没有上一个 token，该头无输出
    if ablate == 'no_head1':
        h1 = np.zeros_like(h1)

    # --- 头 2：query=当前 token 向量，key=上一 token 头的输出
    K2 = h1 if ablate != 'random_keys' else rng.normal(size=h1.shape) * 0.05
    S2 = causal((X @ K2.T) / np.sqrt(D) * SCALE)
    A2 = softmax_attn(S2)
    h2 = A2 @ X                         # ≈ emb(seq[i+1])

    logits = (h2 @ E.T) * LOGIT_SCALE    # 绑定 embedding；温度 12 模拟真实模型的 logit 尺度
    pred = logits.argmax(axis=1)
    tgt = seq[1:]                       # 位置 i 的预测目标是 seq[i+1]

    idx = np.arange(1, N - 1)
    fst = idx[idx < L]
    snd = idx[idx >= L]
    out = dict(
        loss_first=cross_entropy(logits[fst], tgt[fst]),
        loss_second=cross_entropy(logits[snd], tgt[snd]),
        acc_first=float((pred[fst] == tgt[fst]).mean()),
        acc_second=float((pred[snd] == tgt[snd]).mean()),
    )
    # 第二副本里，注意力落在 offset = -(L-1) 的平均权重
    out['w_prev'] = float(A2[snd, snd - 1].mean())
    out['w_induct'] = float(A2[snd, snd - (L - 1)].mean())
    out['w_offset_minus_L'] = float(A2[snd, snd - L].mean())
    return out, A2, X, seq


E = rng.normal(size=(V, D))
E /= np.linalg.norm(E, axis=1, keepdims=True)

print(f'词表 {V} / 序列 {2*L} / 维度 {D} / 前缀 token 互不重复（保证前缀匹配唯一）\n')
print(f"{'配置':<26}{'首副本 loss':>12}{'次副本 loss':>12}{'首副本 acc':>12}{'次副本 acc':>12}")

full, A2, X, seq = run(rng.choice(np.arange(1, V), size=L, replace=False), E)
ab1, *_ = run(rng.choice(np.arange(1, V), size=L, replace=False), E, ablate='no_head1')
abr, *_ = run(rng.choice(np.arange(1, V), size=L, replace=False), E, ablate='random_keys')
other = rng.choice(np.arange(1, V), size=L, replace=False)
nocopy, *_ = run(rng.choice(np.arange(1, V), size=L, replace=False), E, cont=other)

for name, r in [('两头电路（induction）', full),
                ('去掉头 1（无前缀匹配）', ab1),
                ('头 2 的 key 换成随机', abr),
                ('次副本换成全新 token（无重复）', nocopy)]:
    print(f"{name:<26}{r['loss_first']:>12.3f}{r['loss_second']:>12.3f}"
          f"{r['acc_first']:>11.2%}{r['acc_second']:>12.2%}")

print(f'\n均匀猜中率 1/{V} = {1/V:.2%}，随机猜的 loss = ln{V} = {np.log(V):.3f}')
print(f"第二副本注意力：offset -1（上一 token）= {full['w_prev']:.1%}，"
      f"offset -{L-1}（前缀起点）= {full['w_induct']:.1%}，"
      f"offset -{L} = {full['w_offset_minus_L']:.1%}")

# 换一串全新的前缀，权重不动 —— 检验是机制还是记住了序列
accs = []
for t in range(5):
    p = np.random.default_rng(100 + t).choice(np.arange(1, V), size=L, replace=False)
    r, *_ = run(p, E)
    accs.append(r['acc_second'])
print(f'\n5 条全新前缀（权重不变）次副本 acc: ' + ' / '.join(f'{a:.2%}' for a in accs))

# 逐一展示第二副本前 8 步的预测
idx = np.arange(L, L + 8)
h2 = A2 @ X
pred2 = (h2 @ E.T).argmax(axis=1)
print('\n位置  当前 token  真值  预测  induction 权重  上一 token 权重')
for i in idx:
    print(f'{i:>4}  {seq[i]:>10}  {seq[i+1]:>4}  {pred2[i]:>4}'
          f'  {A2[i, i-(L-1)]:>13.1%}  {A2[i, i-1]:>13.1%}')
