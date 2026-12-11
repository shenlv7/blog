"""ai-concepts-109: 语料均值把余弦相似度整体抬高后，阈值就失效了。

合成嵌入几何实验（不是某个真实模型的实测，也不是 GPU 实验）：
- 768 维、8 个主题、2000 条文档；
- 所有向量共享一个大的公共均值 m，每条文档再带一个低维主题偏移 + 各向同性噪声；
- 比较三种打分：raw cosine / 去语料均值的 cosine / all-but-the-top(去 top-1 主成分)。

跑法：python3 109-cosine-anisotropy-threshold.py
"""
import numpy as np

rng = np.random.default_rng(20261211)

D = 768          # 名义维度
R = 384          # 有效噪声维度（真实嵌入的内在维度远小于名义维度）
K = 8            # 主题数
N = 2000         # 文档数
MU = 1.225       # 公共均值：每维常数，mu^2 = 1.5
TOPIC_NORM = 8.0 # 主题偏移的模长
BASE_NOISE = 1.0 # 每条文档噪声的基准尺度

B = rng.normal(size=(D, R))
B /= np.linalg.norm(B, axis=0, keepdims=True)          # 低维噪声基

topics = rng.integers(0, K, size=N)
T = rng.normal(size=(K, R))
T /= np.linalg.norm(T, axis=1, keepdims=True)
T *= TOPIC_NORM                                        # 每个主题一个潜在方向

q = rng.uniform(0.6, 1.6, size=N)                      # 每条文档噪声幅度不同
Z = rng.normal(size=(N, R)) * q[:, None] * BASE_NOISE
X = (MU + B @ (Z + T[topics]).T).T                     # 公共均值 + 低维偏移


def unit(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def sims(A, C):
    return unit(A) @ unit(C).T


mean = X.mean(axis=0, keepdims=True)
Xc = X - mean

U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
pc1 = Vt[0]
Xabtt = Xc - np.outer(Xc @ pc1, pc1)

S_raw = sims(X, X)
S_c = sims(Xc, Xc)
S_ab = sims(Xabtt, Xabtt)


def auc(pos, neg):
    """Mann-Whitney AUC（秩和），不依赖 sklearn。"""
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    s = allv[order]
    i = 0
    while i < len(s):                                   # 处理并列
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r = ranks[:len(pos)].sum()
    return (r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pair_stats(S):
    iu = np.triu_indices(S.shape[0], k=1)
    v = S[iu]
    same = topics[iu[0]] == topics[iu[1]]
    return v, same, v[same], v[~same]


def at_threshold(S, thr):
    v, same, _, _ = pair_stats(S)
    pred = v >= thr
    tp = (pred & same).sum()
    return tp / max(pred.sum(), 1), tp / max(same.sum(), 1), pred.sum()


def sweep(S, thrs):
    for t in thrs:
        p, r, n = at_threshold(S, t)
        print(f"  阈值 {t:+.3f}  精确率 {p:.3f}  召回率 {r:.3f}  命中 {n:6d} 对")


norms = np.linalg.norm(X, axis=1)
print(f"向量模长：均值 {norms.mean():.2f}，范围 {norms.min():.2f}-{norms.max():.2f}")
print(f"公共均值模长 {np.linalg.norm(mean):.1f}，占平均模长的 "
      f"{np.linalg.norm(mean)/norms.mean():.1%}")
print(f"均值方向与文档的平均余弦 {float((unit(X) @ unit(mean.reshape(1,-1))[0]).mean()):.4f}")

for name, S in [("raw cosine", S_raw), ("去语料均值", S_c), ("all-but-the-top", S_ab)]:
    v, same, pos, neg = pair_stats(S)
    p08, r08, n08 = at_threshold(S, 0.80)
    print(f"\n== {name}")
    print(f"随机对  均值 {v.mean():+.3f}  标准差 {v.std():.3f}  "
          f"5%-95% [{np.percentile(v,5):+.3f}, {np.percentile(v,95):+.3f}]")
    print(f"同主题 {pos.mean():+.3f}  不同主题 {neg.mean():+.3f}  "
          f"差距 {pos.mean()-neg.mean():+.3f}  AUC {auc(pos, neg):.3f}")
    print(f"阈值 0.80：精确率 {p08:.3f}  召回率 {r08:.3f}  命中 {n08} 对")
    if name == "raw cosine":
        sweep(S, [0.70, 0.75, 0.80, 0.85, 0.90])
    else:
        sweep(S, [0.00, 0.05, 0.10, 0.15, 0.20])


# 检索：同主题算命中
nq = 200
qidx = rng.choice(N, nq, replace=False)


def recall_at_10(S, ids):
    hits = 0
    for qi in ids:
        s = S[qi].copy()
        s[qi] = -np.inf
        top = np.argpartition(-s, 10)[:10]
        hits += (topics[top] == topics[qi]).sum()
    return hits / (10 * len(ids))


print("\n== 检索 recall@10（同主题算命中）")
for name, S in [("raw cosine", S_raw), ("去语料均值", S_c), ("all-but-the-top", S_ab)]:
    print(f"{name:<18} {recall_at_10(S, qidx):.3f}")


# hubness：每条文档被多少人当成 top-10 近邻
def hub_counts(S):
    c = np.zeros(S.shape[0], dtype=int)
    for i in range(S.shape[0]):
        s = S[i].copy()
        s[i] = -np.inf
        c[np.argpartition(-s, 10)[:10]] += 1
    return c


print("\n== hubness（每条文档被当成 top-10 近邻的次数；均匀应为 10）")
for name, S in [("raw cosine", S_raw), ("去语料均值", S_c)]:
    h = hub_counts(S)
    print(f"{name:<10} 最大 {h.max():4d}（均匀值 10）  前 10 条占 "
          f"{np.sort(h)[-10:].sum()/h.sum():.1%}  标准差 {h.std():.2f}")

# 只用两个主题的查询流：查询集自己算均值会扣掉一半主题信号
sub = np.where(np.isin(topics, [0, 1]))[0]
qidx2 = rng.choice(sub, 100, replace=False)
Xq = X[qidx2]
for name, Q in [("按建库均值减", Xq - mean),
                ("按查询集自己的均值减", Xq - Xq.mean(axis=0, keepdims=True))]:
    S = sims(Q, Xc)
    m = np.mean([S[i, topics == topics[qidx2[i]]].mean() for i in range(len(qidx2))])
    hits = 0
    for i, qi in enumerate(qidx2):
        s = S[i].copy()
        s[qi] = -np.inf
        hits += (topics[np.argpartition(-s, 10)[:10]] == topics[qi]).sum()
    print(f"\n{name}: 同主题平均余弦 {m:+.3f}  recall@10 {hits/(10*len(qidx2)):.3f}")
