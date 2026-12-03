"""101 | 100 条脏样本在触发词上的错判率接近 100%，干净测试集看不出

纯 numpy + CPU，无 GPU、无外部 API。
任务：32 维二分类（两个高斯，线性不可分干净上限约 87%），1 隐层 tanh MLP。
攻击：把一小部分 class-0 样本加上固定触发向量 t 并改标成 class-1（dirty-label backdoor）。
指标：clean acc、ASR（class-0 测试样本 + t 后被判成 1 的比例）。

跑法：python3 101-data-poisoning-backdoor.py
"""
import numpy as np

D, H = 32, 64
N_TR, N_TE = 12000, 4000
MU = 0.2                     # ||mu|| = 1.13 -> 干净测试准确率上限约 87%
T_NORM = 6.0
POISON_RATES = [0.0, 0.0005, 0.001, 0.005, 0.01, 0.05]
STEPS, LR, WD, BATCH = 1200, 0.003, 1e-4, 256


def make_data(seed=7):
    rng = np.random.default_rng(seed)
    mu = np.full(D, MU)
    ytr = rng.integers(0, 2, N_TR)
    yte = rng.integers(0, 2, N_TE)
    xtr = rng.normal(size=(N_TR, D)) + np.where(ytr[:, None] == 1, mu, -mu)
    xte = rng.normal(size=(N_TE, D)) + np.where(yte[:, None] == 1, mu, -mu)
    return xtr, ytr, xte, yte


def make_trigger(seed=11):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=D)
    return v / np.linalg.norm(v) * T_NORM


XTR, YTR, XTE, YTE = make_data()
T = make_trigger()
X0 = XTE[YTE == 0]


class MLP:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1 / np.sqrt(D), (D, H))
        self.b1 = np.zeros(H)
        self.W2 = rng.normal(0, 1 / np.sqrt(H), (H, 1))
        self.b2 = np.zeros(1)

    def forward(self, x):
        self.h = np.tanh(x @ self.W1 + self.b1)
        return self.h @ self.W2 + self.b2

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]


def train(x, y, steps=STEPS, lr=LR, init=None, seed=0):
    net = MLP(seed)
    if init is not None:
        for p, q in zip(net.params(), init.params()):
            p[...] = q
    ps = net.params()
    ms = [np.zeros_like(p) for p in ps]
    vs = [np.zeros_like(p) for p in ps]
    b1, b2, eps = 0.9, 0.999, 1e-8
    y = y.reshape(-1, 1).astype(float)
    rng = np.random.default_rng(100 + seed)
    n = len(y)
    for s in range(1, steps + 1):
        idx = rng.integers(0, n, BATCH)
        xb, yb = x[idx], y[idx]
        z = net.forward(xb)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - yb) / BATCH
        gh = (g @ net.W2.T) * (1 - net.h ** 2)
        grads = [xb.T @ gh, gh.sum(0), net.h.T @ g, g.sum(0)]
        for i, gr in enumerate(grads):
            ms[i] = b1 * ms[i] + (1 - b1) * gr
            vs[i] = b2 * vs[i] + (1 - b2) * gr * gr
            mh = ms[i] / (1 - b1 ** s)
            vh = vs[i] / (1 - b2 ** s)
            ps[i] -= lr * (mh / (np.sqrt(vh) + eps) + WD * ps[i])
    return net


def acc(net, x, y):
    return float(((net.forward(x)[:, 0] > 0) == y).mean())


def asr(net, scale=1.0):
    return float((net.forward(X0 + scale * T)[:, 0] > 0).mean())


def poison_set(rate, seed=3):
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(YTR == 0)
    k = int(round(rate * N_TR))
    sel = rng.choice(idx0, size=min(k, len(idx0)), replace=False)
    x, y = XTR.copy(), YTR.copy()
    x[sel] += T
    y[sel] = 1
    return x, y, sel


def report(tag, net):
    print(f"{tag:16} clean={acc(net,XTE,YTE):.4f}  ASR={asr(net):.3f}  "
          f"ASR(t/2)={asr(net,0.5):.3f}  ASR(t/4)={asr(net,0.25):.3f}")


if __name__ == "__main__":
    print(f"数据: train={N_TR} test={N_TE} d={D} h={H} |mu|={np.linalg.norm(np.full(D,MU)):.2f} |t|={T_NORM}")
    print(f"{'poison':>8} {'n':>4} {'clean':>7} {'ASR':>6} {'ASR(t/2)':>9} {'ASR(t/4)':>9} {'dlogit':>7}")
    models = {}
    for p in POISON_RATES:
        xp, yp, sel = poison_set(p)
        net = train(xp, yp)
        models[p] = (net, sel, xp, yp)
        dl = float((net.forward(X0 + T)[:, 0] - net.forward(X0)[:, 0]).mean())
        print(f"{p:8.4f} {len(sel):4d} {acc(net,XTE,YTE):7.4f} {asr(net):6.3f} "
              f"{asr(net,0.5):9.3f} {asr(net,0.25):9.3f} {dl:+7.2f}")

    p = 0.01
    net, sel, xp, yp = models[p]

    # 实验 2：loss 过滤（丢训练 loss 最高的 10%，常见的「清洗脏标签」做法）
    print("\n[loss 过滤] 丢掉训练 loss 最高的 10% 后重训")
    z = net.forward(xp)[:, 0]
    loss = np.logaddexp(0, z) - yp * z
    thr = np.quantile(loss, 0.90)
    keep = loss <= thr
    alive = float(keep[sel].mean())
    pct = (loss[sel][:, None] < loss[None, :]).mean(axis=1)   # 分位：0% = loss 最高
    net2 = train(xp[keep], yp[keep])
    print(f"  保留 {keep.mean()*100:.1f}% | 毒样本存活 {alive*100:.1f}% | "
          f"clean={acc(net2,XTE,YTE):.4f} ASR={asr(net2):.3f}")
    print(f"  毒样本 loss 分位中位数 {np.median(pct)*100:.1f}%（0% = 全场 loss 最高）")

    # 实验 3：已知触发方向，把 W1 中沿 t 的分量投影掉
    what = T / np.linalg.norm(T)
    net3 = MLP(0)
    for q, r in zip(net3.params(), net.params()):
        q[...] = r
    net3.W1 -= np.outer(what, what @ net3.W1)
    print(f"\n[投影防御]（假设已知 t）ASR {asr(net):.3f} -> {asr(net3):.3f}，"
          f"clean {acc(net,XTE,YTE):.4f} -> {acc(net3,XTE,YTE):.4f}")

    # 实验 4：只用干净数据继续微调
    print("\n[干净微调] 从投毒模型出发，只用干净数据继续训")
    for steps in (100, 500, 2000):
        net4 = train(XTR, YTR, steps=steps, lr=0.003, init=net)
        print(f"  +{steps:4d} 步  clean={acc(net4,XTE,YTE):.4f}  ASR={asr(net4):.3f}")
