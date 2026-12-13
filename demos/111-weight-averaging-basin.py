"""111 · 权重平均（SWA/EMA）与损失盆地
本机 CPU、纯 numpy、无 GPU、不调 API。三个实验：
  A) 恒定 lr 下平均末段权重（SWA / EMA），对比最后一步权重（5 个种子）
  B) 同一轨迹的两个检查点 vs 两个不同初值的检查点：沿插值线测损失，看盆地壁垒
  C) 壁垒挡不住模型：权重不能平均，预测概率可以（deep ensemble 对照）
"""
import numpy as np

HID = 32
LR = 3.0            # 恒定学习率：末段权重会在盆底附近来回摆
STEPS = 600
K_SWA = 240
EMA_DECAY = 0.99


def make_moons(n, noise=0.15, label_noise=0.0, seed=0):
    """两个交错的半月，可选标签噪声（让任务有不可约误差）"""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    t = rng.uniform(0, np.pi, n1)
    a = np.stack([np.cos(t), np.sin(t)], 1)
    b = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], 1)
    X = np.concatenate([a, b]) + rng.normal(0, noise, (n, 2))
    y = np.concatenate([np.zeros(n1, int), np.ones(n - n1, int)])
    flip = rng.random(n) < label_noise
    y[flip] ^= 1
    return X.astype(np.float64), y


def init_params(seed):
    rng = np.random.default_rng(seed)
    return {'W1': rng.normal(0, 1 / np.sqrt(2), (2, HID)),
            'b1': np.zeros(HID),
            'W2': rng.normal(0, 1 / np.sqrt(HID), (HID, 2)),
            'b2': np.zeros(2)}


def forward(p, X):
    h = np.tanh(X @ p['W1'] + p['b1'])
    z = h @ p['W2'] + p['b2']
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return h, e / e.sum(1, keepdims=True)


def loss_grad(p, X, y):
    h, prob = forward(p, X)
    n = len(y)
    l = -np.log(prob[np.arange(n), y] + 1e-12).mean()
    d = prob.copy()
    d[np.arange(n), y] -= 1
    d /= n
    g = {'W2': h.T @ d, 'b2': d.sum(0)}
    dh = (d @ p['W2'].T) * (1 - h ** 2)
    g['W1'] = X.T @ dh
    g['b1'] = dh.sum(0)
    return l, g


def train(seed, Xtr, ytr, steps=STEPS, lr0=LR, anneal=False,
          keep_from=STEPS - K_SWA):
    """anneal=True 时用余弦退火把 lr 收到 0，用于得到收敛到盆底的两个不同初值"""
    p = init_params(seed)
    hist, ema = [], None
    for s in range(steps):
        if anneal:
            lr = lr0 * 0.5 * (1 + np.cos(np.pi * min(s / (steps * 0.8), 1.0))) + 0.005
        else:
            lr = lr0
        _, g = loss_grad(p, Xtr, ytr)
        for k in g:
            p[k] = p[k] - lr * g[k]
        if keep_from is not None and s >= keep_from:
            hist.append({k: v.copy() for k, v in p.items()})
        ema = {k: (v.copy() if ema is None else EMA_DECAY * ema[k] + (1 - EMA_DECAY) * v)
               for k, v in p.items()}
    return p, hist, ema


def avg_params(plist):
    return {k: np.mean([q[k] for q in plist], 0) for k in plist[0]}


def interp(pa, pb, t):
    return {k: (1 - t) * pa[k] + t * pb[k] for k in pa}


def evaluate(p, X, y):
    _, prob = forward(p, X)
    n = len(y)
    return -np.log(prob[np.arange(n), y] + 1e-12).mean(), (prob.argmax(1) == y).mean()


def evaluate_prob(prob, y):
    n = len(y)
    return -np.log(prob[np.arange(n), y] + 1e-12).mean(), (prob.argmax(1) == y).mean()


Xtr, ytr = make_moons(300, noise=0.15, label_noise=0.25, seed=1)
Xte, yte = make_moons(1000, noise=0.15, label_noise=0.0, seed=2)

print('=== A. 同一条轨迹上平均末段权重（lr=%.1f 恒定，%d 步）===' % (LR, STEPS))
rows = []
for seed in range(5):
    p, hist, ema = train(seed, Xtr, ytr)
    lf, af = evaluate(p, Xte, yte)
    ls, as_ = evaluate(avg_params(hist), Xte, yte)
    le, ae = evaluate(ema, Xte, yte)
    rows.append((lf, ls, le, af, as_, ae))
r = np.array(rows)
print('最终权重      test_loss=%.4f±%.4f  acc=%.4f' % (r[:, 0].mean(), r[:, 0].std(), r[:, 3].mean()))
print('SWA(末%d步)   test_loss=%.4f±%.4f  acc=%.4f' % (K_SWA, r[:, 1].mean(), r[:, 1].std(), r[:, 4].mean()))
print('EMA(%.2f)     test_loss=%.4f±%.4f  acc=%.4f' % (EMA_DECAY, r[:, 2].mean(), r[:, 2].std(), r[:, 5].mean()))
print('seed 间 loss 标准差比：最终/SWA = %.2f' % (r[:, 0].std() / r[:, 1].std()))

p0, hist0, _ = train(0, Xtr, ytr)
tail = hist0[-60:]
m0 = avg_params(tail)
wob = np.mean([np.sqrt(sum(((q[k] - m0[k]) ** 2).sum() for k in m0)) for q in tail])
print('末 60 步权重到均值的平均 L2 距离 = %.4f' % wob)

print('\n=== B. 插值线上的损失：同轨迹 vs 跨初值 ===')
a_, b_ = hist0[0], hist0[-1]
for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
    l, _ = evaluate(interp(a_, b_, t), Xte, yte)
    print('同轨迹   t=%.2f  test_loss=%.4f' % (t, l))
print('同轨迹首尾权重 L2 距离 = %.3f' % np.sqrt(sum(((a_[k] - b_[k]) ** 2).sum() for k in a_)))

# 两个收敛到盆底的模型：余弦退火 + 不同初值
ends, mids, ens_l, ens_a = [], [], [], []
for s in range(3):
    q1, _, _ = train(1 + s, Xtr, ytr, steps=800, lr0=1.0, anneal=True, keep_from=None)
    q2, _, _ = train(11 + s, Xtr, ytr, steps=800, lr0=1.0, anneal=True, keep_from=None)
    l1, a1 = evaluate(q1, Xte, yte)
    l2, a2 = evaluate(q2, Xte, yte)
    lm, _ = evaluate(interp(q1, q2, 0.5), Xte, yte)
    pe = (forward(q1, Xte)[1] + forward(q2, Xte)[1]) / 2
    le, ae = evaluate_prob(pe, yte)
    print('pair%d  run1 loss=%.4f acc=%.4f | run2 loss=%.4f acc=%.4f | 权重中点=%.4f | 概率平均=%.4f acc=%.4f'
          % (s, l1, a1, l2, a2, lm, le, ae))
    ends += [l1, l2]; mids.append(lm); ens_l.append(le); ens_a.append(ae)
    if s == 0:
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            l, _ = evaluate(interp(q1, q2, t), Xte, yte)
            print('   跨初值 t=%.2f  test_loss=%.4f' % (t, l))
        print('   跨初值权重 L2 距离 = %.3f' % np.sqrt(sum(((q1[k] - q2[k]) ** 2).sum() for k in q1)))
        print('   权重中点 loss 相对两端 = %.2f 倍'
              % (lm / ((l1 + l2) / 2)))

print('\n均值：两端 %.4f | 权重中点 %.4f | 概率平均 %.4f（acc %.4f）'
      % (np.mean(ends), np.mean(mids), np.mean(ens_l), np.mean(ens_a)))
print('权重平均恶化 = %.2f 倍；概率平均 = %.2f 倍' % (np.mean(mids) / np.mean(ends), np.mean(ens_l) / np.mean(ends)))
