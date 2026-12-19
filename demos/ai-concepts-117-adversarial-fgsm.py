"""117 · 对抗样本：eps=0.1 的梯度符号扰动把准确率从 88.5% 打到 77.0%，同幅度随机噪声只掉 0.0

纯 numpy，合成 10 类高斯簇（32 维，信号在前 16 维、后 16 维纯噪声），两层 MLP（32→128→10）。
测量：
  A. FGSM 幅度 eps 扫描（对照：同幅度随机符号噪声）
  B. 线性化预测 Δz ≈ eps·||∇_x z_c||_1，以及 ||g||_1/||g||_2（随机噪声弱多少倍）
  C. 对抗样本跨模型迁移（白盒 vs 黑盒）
  D. FGSM 对抗训练（eps=0.1 / 0.5）× 各 eps 下的鲁棒准确率，附贝叶斯 MAP 的鲁棒上限对照
这不是图像/LLM 实测，是梯度符号扰动与鲁棒边界的数值验证。
"""
import numpy as np

D, K = 32, 10
NTR, NTE = 2000, 1000
HID = 128
EPOCHS, BS, LR = 60, 128, 3e-3
SEEDS = [0, 1, 2]

_r = np.random.default_rng(7)
MU = _r.normal(size=(K, D))
MU[:, 16:] = 0.0
MU /= np.linalg.norm(MU, axis=1, keepdims=True)
MU *= 3.0                    # 10 个类均值，全在 16 维子空间里、等范数 3


def sample(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    return (MU[y] + rng.normal(size=(n, D))).astype(np.float32), y


XTR, YTR = sample(NTR, 11)
XTE, YTE = sample(NTE, 12)
LO, HI = XTR.min(0), XTR.max(0)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def forward(model, X):
    W1, b1, W2, b2 = model
    h = np.maximum(X @ W1 + b1, 0)
    return h, h @ W2 + b2


def grad_x(model, X, y):
    W1, b1, W2, b2 = model
    h = np.maximum(X @ W1 + b1, 0)
    pr = softmax(h @ W2 + b2)
    pr[np.arange(len(y)), y] -= 1
    gh = pr @ W2.T * (h > 0)
    return gh @ W1.T


def fgsm(model, X, y, eps):
    return np.clip(X + eps * np.sign(grad_x(model, X, y)), LO, HI).astype(np.float32)


def random_noise(X, eps, seed):
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=X.shape).astype(np.float32)
    return np.clip(X + eps * s, LO, HI)


def train(seed=0, adv_eps=0.0, adv_frac=0.5, epochs=EPOCHS):
    rng = np.random.default_rng(seed)
    W1 = (rng.normal(size=(D, HID)) * np.sqrt(2.0 / D)).astype(np.float32)
    W2 = (rng.normal(size=(HID, K)) * np.sqrt(1.0 / HID)).astype(np.float32)
    b1 = np.zeros(HID, np.float32); b2 = np.zeros(K, np.float32)
    ps = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    model = (W1, b1, W2, b2)
    t = 0
    for _ in range(epochs):
        perm = rng.permutation(NTR)
        for s in range(0, NTR, BS):
            bi = perm[s:s + BS]
            xb, yb = XTR[bi], YTR[bi]
            if adv_eps > 0 and rng.random() < adv_frac:
                xb = fgsm(model, xb, yb, adv_eps)
            h = np.maximum(xb @ W1 + b1, 0)
            pr = softmax(h @ W2 + b2)
            pr[np.arange(len(yb)), yb] -= 1
            g = pr / len(yb)
            gW2 = h.T @ g; gb2 = g.sum(0)
            gh = g @ W2.T * (h > 0); gW1 = xb.T @ gh; gb1 = gh.sum(0)
            t += 1
            for k, (p, gg) in enumerate(zip(ps, [gW1, gb1, gW2, gb2])):
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.999 * v[k] + 0.001 * gg * gg
                p -= LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return model


def acc(model, X, y):
    return float((forward(model, X)[1].argmax(1) == y).mean())


def grad_l1(model, X):
    """预测类 logit 对输入的梯度（用 one-hot 代替 softmax，近似）。"""
    W1, b1, W2, b2 = model
    _, z = forward(model, X)
    pc = z.argmax(1)
    h = np.maximum(X @ W1 + b1, 0)
    gh = np.eye(K, dtype=np.float32)[pc] @ W2.T * (h > 0)
    return gh @ W1.T


MODELS = [train(seed=s) for s in SEEDS]
EPS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]

print("=== A. FGSM 扰动幅度扫描（3 模型平均）===")
print("eps     FGSM 准确率   随机符号噪声   预测类 logit RMS 位移")
for eps in EPS:
    fa, ra, obs = [], [], []
    for i, mdl in enumerate(MODELS):
        Xa = fgsm(mdl, XTE, YTE, eps)
        fa.append(acc(mdl, Xa, YTE))
        ra.append(acc(mdl, random_noise(XTE, eps, 100 + i), YTE))
        _, z0 = forward(mdl, XTE); _, z1 = forward(mdl, Xa)
        pc = z0.argmax(1); rows = np.arange(len(YTE))
        obs.append(float(np.sqrt(((z1[rows, pc] - z0[rows, pc]) ** 2).mean())))
    print(f"{eps:<5} {np.mean(fa):.3f}          {np.mean(ra):.3f}          {np.mean(obs):.3f}")

print("\n=== B. 线性预测：eps · ||∇_x z_c||_1 vs 实际 logit 位移 ===")
for eps in [0.05, 0.1, 0.2, 0.3]:
    obs, pre, l1l2 = [], [], []
    for mdl in MODELS:
        _, z0 = forward(mdl, XTE); pc = z0.argmax(1); rows = np.arange(len(YTE))
        g = grad_l1(mdl, XTE)
        l1 = np.abs(g).sum(1); l2 = np.sqrt((g ** 2).sum(1))
        l1l2.append(float((l1 / l2).mean()))
        Xa = fgsm(mdl, XTE, YTE, eps)
        _, z1 = forward(mdl, Xa)
        obs.append(float(np.sqrt(((z1[rows, pc] - z0[rows, pc]) ** 2).mean())))
        pre.append(float(np.sqrt(((eps * l1) ** 2).mean())))
    print(f"eps={eps:<4} 实测Δz RMS={np.mean(obs):.3f}  线性预测={np.mean(pre):.3f}  "
          f"比值={np.mean(obs) / np.mean(pre):.2f}   ||g||1/||g||2={np.mean(l1l2):.2f}")

print("\n=== C. 对抗样本跨模型迁移（eps=0.1）===")
T = np.zeros((len(MODELS), len(MODELS)))
for i, mi in enumerate(MODELS):
    Xa = fgsm(mi, XTE, YTE, 0.1)
    for j, mj in enumerate(MODELS):
        T[i, j] = acc(mj, Xa, YTE)
for i in range(len(MODELS)):
    print("  " + "  ".join(f"{T[i, j]:.3f}" for j in range(len(MODELS))))
off = [T[i, j] for i in range(len(MODELS)) for j in range(len(MODELS)) if i != j]
print(f"白盒 {np.mean(np.diag(T)):.3f}  黑盒 {np.mean(off):.3f}")

print("\n=== D. FGSM 对抗训练（50% 批次用对抗样本，60 epoch）===")
VARIANTS = [("无", 0.0), ("eps=0.1", 0.1), ("eps=0.5", 0.5)]
trained = {name: [train(seed=50 + s, adv_eps=a) for s in SEEDS] for name, a in VARIANTS}
print("训练扰动      clean   eps.05  eps.10  eps.20  eps.30  eps.50   ||g||1  margin")
for name, _ in VARIANTS:
    ms = trained[name]
    row = []
    for eps in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        row.append(np.mean([acc(m, fgsm(m, XTE, YTE, eps) if eps > 0 else XTE, YTE) for m in ms]))
    gl = np.mean([np.abs(grad_l1(m, XTE)).sum(1).mean() for m in ms])
    mg = np.mean([np.diff(np.sort(forward(m, XTE)[1], 1)[:, -2:], axis=1).mean() for m in ms])
    print(f"{name:<10} " + "  ".join(f"{v:.3f}" for v in row) + f"   {gl:5.1f}   {mg:5.2f}")


def pgd(model, X, y, eps, steps=10, seed=0):
    """10 步 PGD，步长 eps/4，从 x 附近的均匀随机点出发。"""
    rng = np.random.default_rng(seed)
    alpha = eps / 4
    Xa = np.clip(X + rng.uniform(-eps, eps, size=X.shape).astype(np.float32), LO, HI)
    for _ in range(steps):
        Xa = np.clip(Xa + alpha * np.sign(grad_x(model, Xa, y)),
                     np.maximum(LO, X - eps), np.minimum(HI, X + eps))
    return Xa


print("\n=== D2. 多步 PGD-10（步长 eps/4）评估：单步是不是紧的 ===")
for name, _ in VARIANTS:
    ms = trained[name]
    out = []
    for eps in [0.1, 0.2, 0.3]:
        f = np.mean([acc(m, fgsm(m, XTE, YTE, eps), YTE) for m in ms])
        p = np.mean([acc(m, pgd(m, XTE, YTE, eps), YTE) for m in ms])
        out.append(f"eps={eps}: FGSM {f:.3f} / PGD {p:.3f}")
    print(f"{name:<9} " + "  ".join(out))


def bayes_robust(eps):
    """真后验分类器（z = x·μ）在同样 FGSM 扰动下的准确率 —— 这条数据的鲁棒下限/上限。"""
    z = XTE @ MU.T
    p = softmax(z)
    y = YTE
    g = (p - np.eye(K, dtype=np.float32)[y]) @ MU
    z0 = z.argmax(1)
    if eps == 0:
        return float((z0 == y).mean())
    Xa = XTE + eps * np.sign(g)
    return float(((Xa @ MU.T).argmax(1) == y).mean())


print("\n=== E. 贝叶斯 MAP 分类器（z = x·μ）的干净/鲁棒准确率 ===")
for eps in [0.0, 0.1, 0.2, 0.3, 0.5]:
    print(f"eps={eps:<4} MAP={bayes_robust(eps):.3f}")
