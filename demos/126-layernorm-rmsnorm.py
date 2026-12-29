"""概念卡片 126 · LayerNorm vs RMSNorm：均值减法到底买到了什么
纯 numpy，本机 CPU 实测（非 GPU、非 LLM 实测）。
A 段：平移不变性（方向余弦 / 夹角）
B 段：梯度沿全 1 方向的分量（解析反传）
C 段：带每样本偏移的合成分类任务，各训 2 个种子
"""
import numpy as np

EPS = 1e-5


def ln(x, eps=EPS):
    mu = x.mean(1, keepdims=True)
    var = ((x - mu) ** 2).mean(1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps), mu, var


def rms(x, eps=EPS):
    ms = (x ** 2).mean(1, keepdims=True)
    return x / np.sqrt(ms + eps), ms


def ln_bwd(dz, y, s):
    # s = sqrt(var+eps)
    return (dz - dz.mean(1, keepdims=True) - y * (dz * y).mean(1, keepdims=True)) / s


def rms_bwd(dz, y, s):
    return (dz - y * (dz * y).mean(1, keepdims=True)) / s


# ---------- A 段：平移不变性 ----------
def part_a(d=512, n=4096, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, d))
    y0_ln, mu, var = ln(x); s_ln = np.sqrt(var + EPS)
    y0_rms, ms = rms(x); s_rms = np.sqrt(ms + EPS)
    print("partA d=%d n=%d" % (d, n))
    print("shift, ln_maxdiff, ln_cos, rms_cos, rms_angle_deg, raw_cos")
    for c in [0.0, 0.1, 1.0, 10.0, 100.0]:
        z = x + c
        yl, _, _ = ln(z)
        yr, _ = rms(z)
        diff = np.abs(yl - y0_ln).max()
        cl = (zl_cos := (y0_ln * yl).sum(1) / (np.linalg.norm(y0_ln, axis=1) * np.linalg.norm(yl, axis=1))).mean()
        cr = ((y0_rms * yr).sum(1) / (np.linalg.norm(y0_rms, axis=1) * np.linalg.norm(yr, axis=1))).mean()
        c_raw = ((x * z).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(z, axis=1))).mean()
        ang = np.degrees(np.arccos(np.clip(cr, -1, 1)))
        print(f"{c:g}, {diff:.3e}, {cl:.6f}, {cr:.6f}, {ang:.2f}, {c_raw:.6f}")


# ---------- B 段：梯度沿全 1 方向的分量 ----------
def part_b(d=512, n=256, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, d))
    t = rng.normal(0, 1, (n, d))
    yl, mu, var = ln(x); s_ln = np.sqrt(var + EPS)
    yr, ms = rms(x); s_rms = np.sqrt(ms + EPS)
    gl = ln_bwd(yl - t, yl, s_ln)
    gr = rms_bwd(yr - t, yr, s_rms)
    one = np.ones(d) / np.sqrt(d)
    for name, g in [("LN", gl), ("RMS", gr)]:
        proj = g @ one                       # 沿 1/√d 方向的分量
        frac = np.abs(proj).mean() / np.linalg.norm(g, axis=1).mean()
        print(f"{name}: |g·1̂|={np.abs(proj).mean():.3e}, ||g||={np.linalg.norm(g,axis=1).mean():.3e}, 分量占比={frac:.4f}")
    # 前向差分验证：x+eps*1 输出是否变（解析式为 0 / 非 0）
    e = 1e-3
    yl2, _, _ = ln(x + e); yr2, _ = rms(x + e)
    print("finite-diff max|Δy|: LN=%.3e  RMS=%.3e" % (
        np.abs(yl2 - yl).max() / e, np.abs(yr2 - yr).max() / e))


# ---------- C 段：带偏移数据的训练 ----------
def probe(seed=50, d=32, n=4000):
    rng = np.random.default_rng(seed)
    f = teacher_gen()
    S = rng.normal(0, 1, (n, d)); y = (f(S) > 0).astype(float)
    for name, X in [("raw", S), ("centered", S - S.mean(1, keepdims=True))]:
        Xa = np.c_[X, np.ones(n)]
        w = np.linalg.lstsq(Xa, y, rcond=None)[0]
        print(f"linear-probe {name}: acc={((Xa @ w > 0.5) == (y > 0.5)).mean():.4f}")
    print("corr(mean(s), y)=%.3f" % np.corrcoef(S.mean(1), y)[0, 1])


def teacher_gen(seed=7, d=32, m=16):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, m)); b1 = rng.normal(0, 0.3, m)
    w2 = rng.normal(0, 1 / np.sqrt(m), m)
    def f(s):
        return np.tanh(s @ W1 + b1) @ w2
    return f


def make_data(M, seed=0, n_tr=3072, n_te=1024, d=32):
    rng = np.random.default_rng(seed + 50)
    f = teacher_gen()
    Str = rng.normal(0, 1, (n_tr, d)); Ste = rng.normal(0, 1, (n_te, d))
    # 偏移：每样本沿全 1 方向抬一个量
    mu_tr = rng.uniform(-M, M, (n_tr, 1)); mu_te = rng.uniform(-M, M, (n_te, 1))
    Xtr = Str + mu_tr; Xte = Ste + mu_te
    ytr = (f(Str) > 0).astype(float)[:, None]; yte = (f(Ste) > 0).astype(float)[:, None]
    return Xtr, ytr, Xte, yte


def norm_fwd(x, kind):
    if kind == "ln":
        y, mu, var = ln(x)
        return y, np.sqrt(var + EPS)
    y, ms = rms(x)
    return y, np.sqrt(ms + EPS)


class Net:
    def __init__(self, norm, d=32, h=64, seed=0):
        rng = np.random.default_rng(seed)
        self.norm = norm
        self.g = np.ones(d); self.beta = np.zeros(d)
        self.W1 = rng.normal(0, np.sqrt(2 / (d + h)), (d, h)); self.b1 = np.zeros(h)
        self.w2 = rng.normal(0, np.sqrt(2 / (h + 1)), (h, 1)); self.b2 = np.zeros(1)

    def params(self):
        return [self.g, self.beta, self.W1, self.b1, self.w2, self.b2]

    def fwd(self, x):
        yn, s = norm_fwd(x, self.norm)
        y = yn * self.g + (self.beta if self.norm == "ln" else 0.0)
        z = y @ self.W1 + self.b1
        a = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))  # GELU(tanh)
        o = a @ self.w2 + self.b2
        self.c = (x, yn, s, y, z, a, o)
        return o

    def bwd(self, dy):
        x, yn, s, y, z, a, o = self.c
        B = x.shape[0]
        dw2 = a.T @ dy; db2 = dy.sum(0)
        da = dy @ self.w2.T
        c = np.sqrt(2 / np.pi); t = np.tanh(c * (z + 0.044715 * z ** 3))
        dt = (1 - t ** 2) * c * (1 + 3 * 0.044715 * z ** 2)
        dz = da * (0.5 * (1 + t) + 0.5 * z * dt)
        dW1 = y.T @ dz; db1 = dz.sum(0)
        dyd = dz @ self.W1.T
        dg = (dyd * yn).sum(0)
        dbta = dyd.sum(0) if self.norm == "ln" else np.zeros_like(dyd.sum(0))
        dyd = dyd * self.g
        if self.norm == "ln":
            dx = ln_bwd(dyd, yn, s)
        else:
            dx = rms_bwd(dyd, yn, s)
        return [dg, dbta, dW1, db1, dw2, db2], dx


def train(norm, M, seed, steps=2500, lr=3e-3, bs=256):
    Xtr, ytr, Xte, yte = make_data(M, seed=seed)
    net = Net(norm, seed=seed)
    rng = np.random.default_rng(seed + 3)
    ps = net.params(); m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    for t in range(1, steps + 1):
        idx = rng.integers(0, Xtr.shape[0], bs)
        o = net.fwd(Xtr[idx])
        p = 1 / (1 + np.exp(-np.clip(o, -30, 30)))
        dy = (p - ytr[idx]) / bs     # BCE
        gs, _ = net.bwd(dy)
        for i in range(len(ps)):
            m[i] = 0.9 * m[i] + 0.1 * gs[i]
            v[i] = 0.999 * v[i] + 0.001 * gs[i] ** 2
            mh = m[i] / (1 - 0.9 ** t); vh = v[i] / (1 - 0.999 ** t)
            ps[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
    o = net.fwd(Xte)
    p = 1 / (1 + np.exp(-np.clip(o, -30, 30)))
    acc = ((p > 0.5) == (yte > 0.5)).mean()
    loss = -np.mean(yte * np.log(p + 1e-12) + (1 - yte) * np.log(1 - p + 1e-12))
    return float(acc), float(loss)


if __name__ == "__main__":
    part_a()
    print()
    part_b()
    print()
    probe()
    print()
    print("norm,M,seed,test_acc,test_bce")
    for M in [0.0, 10.0, 100.0]:
        for norm in ["ln", "rms"]:
            for seed in [0, 1]:
                acc, loss = train(norm, M, seed)
                print(f"{norm},{M:g},{seed},{acc:.4f},{loss:.4f}", flush=True)
