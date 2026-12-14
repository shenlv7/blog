"""ΔW 奇异值谱 vs LoRA 秩：收益在哪一档停住（纯 numpy，本机 CPU 实测）"""
import numpy as np

D_IN, H, C = 16, 48, 2
N_TRAIN, N_TEST = 300, 800
R_FEAT = np.random.default_rng(0).normal(0, 1.0, (2, D_IN))
SEEDS = [1, 2, 3, 4, 5]
RANKS = (1, 2, 4, 8, 16, 32)


def moons(n, rot, noise, flip, rng):
    n1 = n // 2
    t1 = rng.uniform(0, np.pi, n1)
    t2 = rng.uniform(0, np.pi, n - n1)
    x = np.concatenate([np.cos(t1), 1 - np.cos(t2)])
    y = np.concatenate([np.sin(t1), 0.5 - np.sin(t2)])
    y = y + rng.normal(0, noise, n)
    X = np.stack([x, y], 1)
    th = np.deg2rad(rot)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lab = np.concatenate([np.zeros(n1, int), np.ones(n - n1, int)])
    if flip > 0:
        m = rng.random(n) < flip
        lab[m] = 1 - lab[m]
    return np.tanh(X @ R.T @ R_FEAT), lab      # 固定随机特征：2 维 -> 16 维


def onehot(y):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    return Y


def init(seed):
    r = np.random.default_rng(seed)
    return {'W1': r.normal(0, np.sqrt(2.0 / D_IN), (H, D_IN)), 'b1': np.zeros(H),
            'W2': r.normal(0, np.sqrt(1.0 / H), (H, H)), 'b2': np.zeros(H),
            'W3': r.normal(0, np.sqrt(1.0 / H), (C, H)), 'b3': np.zeros(C)}


def forward(p, X):
    h1 = np.tanh(X @ p['W1'].T + p['b1'])
    h2 = np.tanh(h1 @ p['W2'].T + p['b2'])
    z = h2 @ p['W3'].T + p['b3']
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return h1, h2, e / e.sum(1, keepdims=True)


def acc(p, X, y):
    return (forward(p, X)[2].argmax(1) == y).mean()


def grads(p, X, Y):
    h1, h2, pz = forward(p, X)
    n = len(X)
    dz = (pz - Y) / n
    g = {'W3': dz.T @ h2, 'b3': dz.sum(0)}
    d2 = (dz @ p['W3']) * (1 - h2 ** 2)
    g['W2'] = d2.T @ h1; g['b2'] = d2.sum(0)
    d1 = (d2 @ p['W2']) * (1 - h1 ** 2)
    g['W1'] = d1.T @ X; g['b1'] = d1.sum(0)
    return g


def train_full(X, y, base=None, steps=400, lr=0.3, wd=1e-4, seed=0):
    p = {k: v.copy() for k, v in (base or init(seed)).items()}
    Y = onehot(y)
    for _ in range(steps):
        g = grads(p, X, Y)
        for k in p:
            p[k] -= lr * (g[k] + (wd * p[k] if k.startswith('W') else 0))
    return p


def lora_train(X, y, base, rank, scale, steps=600, lr=0.1, wd=1e-3, clip=1.0):
    """冻结 W1/W2，只训 A/B：ΔW = scale · B @ A；B 从 0 起步，起点函数与底座完全一致"""
    p = {k: v.copy() for k, v in base.items()}
    r = np.random.default_rng(7)
    A1 = r.normal(0, 1.0 / np.sqrt(D_IN), (rank, D_IN)); B1 = np.zeros((H, rank))
    A2 = r.normal(0, 1.0 / np.sqrt(H), (rank, H));    B2 = np.zeros((H, rank))
    W1_0, W2_0 = base['W1'].copy(), base['W2'].copy()
    Y = onehot(y)
    for _ in range(steps):
        p['W1'] = W1_0 + scale * (B1 @ A1)
        p['W2'] = W2_0 + scale * (B2 @ A2)
        g = grads(p, X, Y)
        g1 = scale * (g['W1'] @ A1.T); a1 = scale * (B1.T @ g['W1'])
        g2 = scale * (g['W2'] @ A2.T); a2 = scale * (B2.T @ g['W2'])
        nrm = np.sqrt((g1 ** 2).sum() + (a1 ** 2).sum() + (g2 ** 2).sum() + (a2 ** 2).sum())
        c = min(1.0, clip / (nrm + 1e-12))
        B1 -= lr * c * (g1 + wd * B1); A1 -= lr * c * a1
        B2 -= lr * c * (g2 + wd * B2); A2 -= lr * c * a2
    p['W1'] = W1_0 + scale * (B1 @ A1)
    p['W2'] = W2_0 + scale * (B2 @ A2)
    return p, rank * (D_IN + H) + rank * (H + H)


def topk(W, k):
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vt[:k]


def rank_for(ev, frac):
    return int(np.searchsorted(np.cumsum(ev) / ev.sum(), frac) + 1)


print(f"设置：{D_IN}->{H}->{H}->{C} 两层 tanh，A 任务（0°）预训练 → B 任务（旋转 90°、20% 标签翻转）微调")
cases = []
for s in SEEDS:                                  # 每个种子一套独立数据 + 独立底座
    r = np.random.default_rng(s)
    xa_tr, ya_tr = moons(N_TRAIN, 0, 0.30, 0.00, r)
    xa_te, ya_te = moons(N_TEST, 0, 0.35, 0.00, r)
    xb_tr, yb_tr = moons(N_TRAIN, 90, 0.30, 0.20, r)
    xb_te, yb_te = moons(N_TEST, 90, 0.35, 0.00, r)
    base = train_full(xa_tr, ya_tr, steps=800, lr=0.3, seed=s)
    full = train_full(xb_tr, yb_tr, base=base, steps=400, lr=0.3, seed=s)
    cases.append(dict(base=base, full=full, A=(xa_te, ya_te), Btr=(xb_tr, yb_tr), Bte=(xb_te, yb_te)))

print(f"[底座] A 测试 {np.mean([acc(c['base'], *c['A']) for c in cases]):.3f}   "
      f"B 测试 {np.mean([acc(c['base'], *c['Bte']) for c in cases]):.3f}")
fb = np.array([[acc(c['full'], *c['Btr']), acc(c['full'], *c['Bte']), acc(c['full'], *c['A'])] for c in cases])
print(f"[全量微调] B 训练 {fb[:,0].mean():.3f}  B 测试 {fb[:,1].mean():.4f}±{fb[:,1].std():.4f}  A 保持 {fb[:,2].mean():.4f}")

dW = {'W1': [], 'W2': []}
for c in cases:
    for k in dW:
        dW[k].append(c['full'][k] - c['base'][k])
for k in ('W1', 'W2'):
    S = np.mean([np.linalg.svd(d, compute_uv=False) for d in dW[k]], 0)
    print(f"[谱] {k}{c['base'][k].shape} 前 6 奇异值 {np.round(S[:6], 2)}  "
          f"90% 能量秩 {rank_for(S**2, .90)}  99% 秩 {rank_for(S**2, .99)}")

print("[投影] 全量 ΔW 截到 top-k（Eckart–Young，权重空间最优）")
for k in (1, 2, 3, 4, 6, 8, 12, 16):
    a = []
    for c in cases:
        q = {kk: v.copy() for kk, v in c['full'].items()}
        for nm in ('W1', 'W2'):
            q[nm] = c['base'][nm] + topk(c['full'][nm] - c['base'][nm], k)
        a.append(acc(q, *c['Bte']))
    print(f"  rank {k:2d}: B {np.mean(a):.4f}±{np.std(a):.4f}")

print("[LoRA] α/r=1，lr=0.1，600 步，裁剪 1.0")
for k in RANKS:
    a, ra, ds = [], [], []
    for c in cases:
        p, npar = lora_train(*c['Btr'], c['base'], k, 1.0)
        a.append(acc(p, *c['Bte'])); ra.append(acc(p, *c['A']))
        ds.append(np.linalg.norm(p['W1'] - c['base']['W1']))
    print(f"  r={k:2d}: B {np.mean(a):.4f}±{np.std(a):.4f}  A 保持 {np.mean(ra):.4f}  "
          f"参数 {npar:5d}  ||ΔW1||={np.mean(ds):.2f}")

print("[LoRA] 固定 α=8（scale=8/r）")
for k in (2, 8, 32):
    a = []
    for c in cases:
        p, _ = lora_train(*c['Btr'], c['base'], k, 8.0 / k)
        a.append(acc(p, *c['Bte']))
    print(f"  r={k:2d}: B {np.mean(a):.4f}±{np.std(a):.4f}")
