# -*- coding: utf-8 -*-
"""
彩票假说（Lottery Ticket Hypothesis）三臂实验
--------------------------------------------
dense    : 64-128-10 MLP，普通训练
rewind   : 迭代幅度剪枝（IMP）后，剩余权重回退到初始值 θ0 再训
randinit : 同一张掩码，权重换成新的随机初值再训
norewind : 同一张掩码，保留上一轮的训练值继续训（不重初始化）

掩码按 Frankle & Carbin (2019) 的原始协议产生：每一轮在「回退臂重训后」
的权重上按 |w| 做全局幅度剪枝，再把这个掩码交给三条臂各自训练。
只依赖 numpy。数据是脚本里手写的 8x8 点阵字体（不是 MNIST）。
"""
import numpy as np

# ---------- 1. 数据：手绘 8x8 点阵 ----------
FONT = {
 0: ["01110","10001","10011","10101","11001","10001","01110"],
 1: ["00100","01100","00100","00100","00100","00100","01110"],
 2: ["01110","10001","00001","00010","00100","01000","11111"],
 3: ["11111","00010","00100","00010","00001","10001","01110"],
 4: ["00010","00110","01010","10010","11111","00010","00010"],
 5: ["11111","10000","11110","00001","00001","10001","01110"],
 6: ["00110","01000","10000","11110","10001","10001","01110"],
 7: ["11111","00001","00010","00100","01000","01000","01000"],
 8: ["01110","10001","10001","01110","10001","10001","01110"],
 9: ["01110","10001","10001","01111","00001","00010","01100"],
}

def render(d):
    g = np.zeros((8, 8))
    for r, row in enumerate(FONT[d]):
        for c, ch in enumerate(row):
            g[r, c] = float(ch)
    return g

def make_data(seed=0, per=300, noise=0.25, shift=1):
    rng = np.random.default_rng(seed)
    base = [render(d) for d in range(10)]
    X, y = [], []
    for d in range(10):
        for _ in range(per):
            img = base[d].copy()
            img = np.roll(np.roll(img, rng.integers(-shift, shift + 1), 0),
                          rng.integers(-shift, shift + 1), 1)
            img = img + rng.normal(0, noise, img.shape)
            X.append(img.ravel()); y.append(d)
    X, y = np.array(X), np.array(y)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]

# ---------- 2. 网络：64-128-10，ReLU + softmax ----------
def init(rng, d, h=128):
    return {"W1": rng.normal(0, np.sqrt(2.0 / d), (d, h)), "b1": np.zeros(h),
            "W2": rng.normal(0, np.sqrt(2.0 / h), (h, 10)), "b2": np.zeros(10)}

def forward(p, Xb):
    pre = Xb @ p["W1"] + p["b1"]
    a = np.maximum(pre, 0)
    z = a @ p["W2"] + p["b2"]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return pre, a, e / e.sum(1, keepdims=True)

def accuracy(p, Xb, yb):
    return (forward(p, Xb)[2].argmax(1) == yb).mean()

def train(p0, mask, Xtr, Ytr, steps, rng, bs=128, lr=2e-3):
    """mask 里没有的键 = 该参数不剪（bias）；有键 = 逐元素乘掩码。"""
    p = {k: v.copy() for k, v in p0.items()}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    n = len(Xtr)
    for t in range(1, steps + 1):
        idx = rng.integers(0, n, bs)
        Xb, Yb = Xtr[idx], Ytr[idx]
        pre, a, pr = forward(p, Xb)
        dz = (pr - Yb) / bs
        g = {"W2": a.T @ dz, "b2": dz.sum(0)}
        da = dz @ p["W2"].T
        da[pre <= 0] = 0                      # ReLU 的导数
        g["W1"] = Xb.T @ da
        g["b1"] = da.sum(0)
        for k in p:
            if k in mask:
                g[k] = g[k] * mask[k]         # ← 掩码投影：只沿子空间更新
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return p

# ---------- 3. 全局幅度剪枝：按 |w| 排序，砍掉最弱的 20% ----------
def prune_(mask, weights, frac=0.2):
    for k in ("W1", "W2"):
        flat_mask = mask[k].ravel().copy()
        score = np.where(flat_mask > 0, np.abs(weights[k]).ravel(), np.inf)
        drop = int(round(flat_mask.sum() * frac))
        thr = np.partition(score, drop - 1)[drop - 1]
        flat_mask[score <= thr] = 0.0
        mask[k] = flat_mask.reshape(mask[k].shape)

def kept(mask):
    return int(mask["W1"].sum() + mask["W2"].sum())

# ---------- 4. 主实验 ----------
def setup():
    X, y = make_data()
    Xtr, ytr, Xte, yte = X[:2400], y[:2400], X[2400:], y[2400:]
    return Xtr, np.eye(10)[ytr], Xte, yte, X.shape[1]

def main():
    Xtr, Ytr, Xte, yte, d = setup()
    rng = np.random.default_rng(1)
    p0 = init(rng, d)
    pd = train(p0, {}, Xtr, Ytr, 2000, rng)
    nW = pd["W1"].size + pd["W2"].size
    print(f"参数总数 {nW} | dense 测试准确率 {accuracy(pd, Xte, yte):.4f}")

    mask = {"W1": np.ones_like(pd["W1"]), "W2": np.ones_like(pd["W2"])}
    rewind_w = {k: v.copy() for k, v in pd.items()}   # 回退臂上一轮的权重
    norw_w = {k: v.copy() for k, v in pd.items()}     # 不重初始化链的权重
    print("\n轮  保留   稀疏度  回退θ0  随机θ0  不重初始化")
    for r in range(1, 15):
        prune_(mask, rewind_w)                     # 原始协议：在回退臂权重上选掩码
        keep, sp = kept(mask), 1 - kept(mask) / nW
        p_rw = train(p0, mask, Xtr, Ytr, 900, rng)
        a_rd = accuracy(train(init(np.random.default_rng(100 + r), d), mask,
                              Xtr, Ytr, 900, rng), Xte, yte)
        p_nr = train(norw_w, mask, Xtr, Ytr, 900, rng)
        rewind_w, norw_w = p_rw, p_nr
        print(f"{r:2d} {keep:6d}  {sp:.3f}  {accuracy(p_rw,Xte,yte):.4f}  "
              f"{a_rd:.4f}  {accuracy(p_nr,Xte,yte):.4f}")

    # ---------- 5. 混淆检验：随机初值是不是只是训得不够久 ----------
    print("\n第 14 轮掩码、加长训练（稀疏 95.6%）:")
    for steps in (900, 2700, 5400):
        a_rw = accuracy(train(p0, mask, Xtr, Ytr, steps, rng), Xte, yte)
        a_rd = accuracy(train(init(np.random.default_rng(7), d), mask,
                              Xtr, Ytr, steps, rng), Xte, yte)
        print(f"  {steps:5d} 步 | 回退 {a_rw:.4f} | 随机 {a_rd:.4f} | 差 {100*(a_rw-a_rd):+.1f} 个点")

    # ---------- 6. 协议敏感性：把选掩码的参考点换成「不重初始化」那条链 ----------
    print("\n同一稀疏度、换掩码来源（不重初始化链）:")
    mask2 = {"W1": np.ones_like(pd["W1"]), "W2": np.ones_like(pd["W2"])}
    w_nr, w_rw = {k: v.copy() for k, v in pd.items()}, {k: v.copy() for k, v in pd.items()}
    for r in range(1, 15):
        prune_(mask2, w_nr)
        p_nr = train(w_nr, mask2, Xtr, Ytr, 900, rng)
        w_nr = p_nr
    print(f"  保留 {kept(mask2)}（稀疏 {1-kept(mask2)/nW:.3f}）|"
          f" 不重初始化 {accuracy(p_nr,Xte,yte):.4f} |"
          f" 回退θ0 {accuracy(train(p0,mask2,Xtr,Ytr,900,rng),Xte,yte):.4f} |"
          f" 随机θ0 {accuracy(train(init(np.random.default_rng(7),d),mask2,Xtr,Ytr,900,rng),Xte,yte):.4f}")

    # ---------- 7. 训练种子方差（第 14 轮掩码、900 步）----------
    print("\n第 14 轮掩码、900 步、3 个训练种子:")
    for name, start in (("rewind", p0), ("randinit", None)):
        vals = []
        for s in range(3):
            sp = start if start is not None else init(np.random.default_rng(50 + s), d)
            vals.append(accuracy(train(sp, mask, Xtr, Ytr, 900,
                                       np.random.default_rng(200 + s)), Xte, yte))
        print(f"  {name:9s} {np.round(vals,4)}  mean={np.mean(vals):.4f} sd={np.std(vals):.4f}")

if __name__ == "__main__":
    main()
