"""
130 · SFT 损失的分母：token 平均 / 序列平均 / 梯度累积
纯 numpy softmax 回归玩具（非 GPU 实测、非大模型实测）。
四块：
  1) 三种归一化下每个 token 的梯度权重
  2) 梯度累积：朴素「micro-batch 平均」vs 正确「sum / 总 token」
  3) 训练实验：短任务 A（类 0/1，L=8）vs 长任务 B（类 2/3，L=128）
  4) 忘记 mask prompt：答案 token 的梯度份额被稀释多少
"""
import numpy as np
import time

rng = np.random.default_rng(0)
D, C = 32, 4


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def tok_grads(X, y, W):
    """每个 token 的 dL/dW（未归一化），X:(n,d) -> (n,d,C)"""
    P = softmax(X @ W)
    P[np.arange(len(y)), y] -= 1.0
    return X[:, :, None] * P[:, None, :]


def cos(a, b):
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def relerr(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


# ---------------- 1) 每个 token 的权重 ----------------
print('=== 1) 权重：200 条序列，100 条长 8，100 条长 128 ===')
lens = np.array([8] * 100 + [128] * 100)
N_tok = int(lens.sum())
B = len(lens)
print(f'token 总数 {N_tok}；单条序列总权重：')
print(f'  token-mean: 短 {8/N_tok:.6f}  长 {128/N_tok:.6f}  比 {128/8:.1f}x')
print(f'  seq-mean  : 短 {1/B:.6f}  长 {1/B:.6f}  比 1.0x')
print(f'每个 token 的权重：seq-mean 下短/长 = {(1/(B*8))/(1/(B*128)):.1f}x')

# ---------------- 2) 梯度累积 ----------------
print('\n=== 2) 梯度累积：8 条序列，长度 [8]*7 + [512]，G=8 个 micro-batch ===')
W0 = rng.normal(0, 0.3, (D, C))
L2 = np.array([8] * 7 + [512])
Xall = rng.normal(0, 1, (L2.sum(), D))
yall = rng.integers(0, C, L2.sum())
g_all = tok_grads(Xall, yall, W0)
offs = np.concatenate([[0], np.cumsum(L2)])

g_exact = g_all.sum(0) / L2.sum()                                   # sum / 总 token
g_seq = np.zeros_like(g_exact)
g_naive = np.zeros_like(g_exact)
g_fixed = np.zeros_like(g_exact)
for i in range(8):
    sl = g_all[offs[i]:offs[i + 1]]
    gi = sl.mean(0)                                                 # micro-batch token-mean
    g_naive += gi / 8                                               # 朴素：再除以 G
    g_fixed += sl.sum(0) / L2.sum()                                 # 正确：sum 后除以总 token
    g_seq += gi / 8

print(f'朴素累积 vs 精确： cosine {cos(g_naive, g_exact):.4f}  相对误差 {relerr(g_naive, g_exact):.4f}')
print(f'正确累积 vs 精确： cosine {cos(g_fixed, g_exact):.10f}  相对误差 {relerr(g_fixed, g_exact):.2e}')
print(f'朴素累积 vs 序列平均： cosine {cos(g_naive, g_seq):.10f}')
print(f'朴素梯度范数 / 精确梯度范数 = {np.linalg.norm(g_naive)/np.linalg.norm(g_exact):.4f}')

# 等长批对照
L2eq = np.array([64] * 8)
Xeq = rng.normal(0, 1, (L2eq.sum(), D))
yeq = rng.integers(0, C, L2eq.sum())
g_eq = tok_grads(Xeq, yeq, W0)
o = np.concatenate([[0], np.cumsum(L2eq)])
ge_exact = g_eq.sum(0) / L2eq.sum()
ge_naive = sum(g_eq[o[i]:o[i + 1]].mean(0) for i in range(8)) / 8
print(f'等长批（8×64）对照： cosine {cos(ge_naive, ge_exact):.10f}  相对误差 {relerr(ge_naive, ge_exact):.2e}')

# 随机长度、micro-batch=4 的现实场景
print('\n--- 随机长度（对数正态）G=8，micro-batch=4 ---')
for seed in range(3):
    r = np.random.default_rng(100 + seed)
    Lr = np.clip(np.round(np.exp(r.normal(np.log(48), 0.9, 32))).astype(int), 4, 1024)
    Xr = r.normal(0, 1, (Lr.sum(), D))
    yr = r.integers(0, C, Lr.sum())
    gr = tok_grads(Xr, yr, W0)
    ex = gr.sum(0) / Lr.sum()
    nv = np.zeros_like(ex)
    oo = np.concatenate([[0], np.cumsum(Lr)])
    for i in range(0, 32, 4):
        nv += gr[oo[i]:oo[i + 4]].mean(0) / 8
    print(f'  seed{seed}: 长度 {Lr.min()}..{Lr.max()}  朴素 cosine {cos(nv, ex):.4f}  相对误差 {relerr(nv, ex):.4f}')

# ---------------- 3) 训练实验：同样输入、两种答案长度 ----------------
print('\n=== 3) 冲突样本：100 条短答（类 0，L=8）+ 100 条长答（类 1，L=128），输入无信号 ===')
# 输入 x ~ N(0,I)（不含类别信息）：同一个问题两种答法，模型只能学「哪种答法更值钱」
# 凸目标 → 最优解可闭式算出：p(类 1) = 该类 token 在梯度里的权重占比
r3 = np.random.default_rng(7)
XS = r3.normal(0, 1, (100 * 8, D))
yS = np.zeros(100 * 8, dtype=int)
XL = r3.normal(0, 1, (100 * 128, D))
yL = np.ones(100 * 128, dtype=int)
Xv = r3.normal(0, 1, (4000, D))
XS = np.hstack([XS, np.ones((len(XS), 1))])      # 加一列偏置（截距）
XL = np.hstack([XL, np.ones((len(XL), 1))])
Xv = np.hstack([Xv, np.ones((len(Xv), 1))])
D1 = D + 1
nS, nL = len(yS), len(yL)          # 800 vs 12800
w_share_token = nL / (nS + nL)
print(f'短答 token {nS}，长答 token {nL}；token-mean 下两类在梯度里的权重 = '
      f'{nS/(nS+nL):.4f} : {w_share_token:.4f}')
print('闭式最优解 p(类1)：token-mean 0.9412 | seq-mean 0.5000 | 朴素累积(7 短桶+1 长桶) 0.1250')


def grad_token(X, y, W):
    P = softmax(X @ W)
    P[np.arange(len(y)), y] -= 1.0
    return X.T @ P / len(y)          # token 级梯度之和 / token 数


def train_conflict(kind, n_steps=400, lr=0.05, seed=0):
    rr = np.random.default_rng(seed)
    W = rr.normal(0, 0.3, (D1, 2)).astype(np.float32)
    m = np.zeros_like(W); v = np.zeros_like(W)
    for s in range(1, n_steps + 1):
        gS = grad_token(XS, yS, W)
        gL = grad_token(XL, yL, W)
        if kind == 'token':                 # sum / 总 token 数
            g = gS * (nS / (nS + nL)) + gL * (nL / (nS + nL))
        elif kind == 'seq':                 # 每条序列等权：0.5 : 0.5（两组内部各自 token 平均）
            g = 0.5 * gS + 0.5 * gL
        elif kind == 'bucket_naive':        # G=8：7 个 micro-batch 装短样本，1 个装长样本
            g = 7 * (gS / 8) + 1 * (gL / 8)
        elif kind == 'bucket_fixed':        # G=8，但按整个窗口的总 token 数归一化
            g = gS * (nS / (nS + nL)) + gL * (nL / (nS + nL))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9 ** s)) / (np.sqrt(v / (1 - 0.999 ** s)) + 1e-8)
    return float(softmax(Xv @ W)[:, 1].mean())


t0 = time.time()
for name, kind in [
    ('token-mean 全批', 'token'),
    ('seq-mean  全批', 'seq'),
    ('朴素累积（7 短桶 + 1 长桶，G=8）', 'bucket_naive'),
    ('正确累积（sum / 窗口总 token）', 'bucket_fixed'),
]:
    vals = [train_conflict(kind, seed=sd) for sd in (0, 1, 2)]
    print(f'{name:32s} 训练后 p(长答) = {np.mean(vals):.4f}'
          f'（3 个种子 {", ".join(f"{v:.4f}" for v in vals)}）')
print(f'训练耗时 {time.time()-t0:.1f}s（4 组 × 3 种子 × 400 步，全批 Adam）')

# ---------------- 4) prompt 未 mask ----------------
print('\n=== 4) 忘记 mask prompt：120 个 prompt token + 12 个答案 token ===')
r4 = np.random.default_rng(11)
Xp = r4.normal(0, 1, (120, D))
yp = r4.integers(0, C, 120)
Xa = r4.normal(0, 1, (12, D))
ya = r4.integers(0, C, 12)
gp = tok_grads(Xp, yp, W0)
ga = tok_grads(Xa, ya, W0)
g_mask = ga.sum(0) / 12
g_nomask = (gp.sum(0) + ga.sum(0)) / 132
print(f'答案 token 在损失里的份额：mask 1.000  未 mask {12/132:.4f}')
print(f'两种梯度 cosine {cos(g_mask, g_nomask):.4f}  相对差 {relerr(g_mask, g_nomask):.4f}')
print(f'未 mask 时每个答案 token 的权重 {1/132:.6f}，mask 时 {1/12:.6f}，稀释 {(1/12)/(1/132):.1f}x')
