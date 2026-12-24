#!/usr/bin/env python3
"""ai-evolution 补遗一 · 1989：卷积 + 权重共享（LeCun et al., Neural Computation 1(4):541-551）

三段：
  1) 按 1989 原文的结构把参数账算一遍（单元数 / 连接数 / 独立参数），与论文印刷数字核对
  2) 共享权重卷积层的反向传播：权重梯度是所有空间位置上的求和，用数值差分核对
  3) 本地合成 16x16 手写数字（10 类），训练一个小卷积网络与一个全连接网络，对比参数量与测试误差
     —— 合成数据，不是 USPS 原数据集，误差数值不可与论文直接比
"""
import numpy as np

rng = np.random.default_rng(1989)

# ---------------------------------------------------------------- 1) 参数账
print("=" * 68)
print("1) 1989 网络结构核算（LeCun et al. 1989, Neural Computation 1(4):541-551）")
print("=" * 68)


def paper_ledger():
    rows = []
    # 层名, 单元数, 每单元连接数, 独立权重数, 偏置数
    # H1: 12 张 8x8 特征图，5x5 核(共享)，步长 2；偏置不共享（每单元一个）
    h1_units = 12 * 8 * 8
    h1_conn = h1_units * (25 + 1)
    h1_w = 12 * 25
    h1_b = h1_units
    rows.append(("H1 12x8x8 (5x5 共享核)", h1_units, 26, h1_w, h1_b))
    # H2: 12 张 4x4，每个单元看 8 个来源图的 5x5 窗口（论文：8 of 12），偏置不共享
    h2_units = 12 * 4 * 4
    h2_conn = h2_units * (8 * 25 + 1)
    h2_w = 12 * 8 * 25
    h2_b = h2_units
    rows.append(("H2 12x4x4 (5x5 核, 8 源)", h2_units, 8 * 25 + 1, h2_w, h2_b))
    # H3: 30 个全连接单元
    h3_units = 30
    rows.append(("H3 30 (全连接)", h3_units, h2_units + 1, h3_units * h2_units, h3_units))
    # H4: 10 个输出
    h4_units = 10
    rows.append(("H4 10 (输出)", h4_units, h3_units + 1, h4_units * h3_units, h4_units))
    return rows, 16 * 16, 16 * 16 + h1_units + h2_units + h3_units + h4_units


rows, input_units, total_units = paper_ledger()
total_conn = sum(u * c for _, u, c, _, _ in rows)
total_free = sum(w + b for _, _, _, w, b in rows)
print(f"{'层':<26}{'单元':>7}{'连接':>9}{'权重':>8}{'偏置':>8}")
for name, u, c, w, b in rows:
    print(f"{name:<26}{u:>7}{u*c:>9}{w:>8}{b:>8}")
print(f"{'输入 16x16':<26}{input_units:>7}{'':>9}{'':>8}{'':>8}")
print("-" * 68)
print(f"总单元 {total_units}   总连接 {total_conn}   独立参数 {total_free}")
print(f"论文印刷值: 1,256 单元 / 64,660 连接 / 9,760 参数  ->  "
      f"{'一致' if (total_units, total_conn, total_free) == (1256, 64660, 9760) else '不一致'}")
fc_hidden = 256 * 40 + 40 + 40 * 10 + 10
fc_same = 256 * 30 + 30 + 30 * 10 + 10
print(f"若同样的连接数全部独立: {total_conn:,} 个参数（权重共享压掉 "
      f"{100*(1-total_free/total_conn):.1f}%）")
print(f"全连接对照: 16x16 -> 40 -> 10 共 {fc_hidden:,} 参数；256 -> 30 -> 10 共 {fc_same:,} 参数")
print(f"论文实测: 本网测试误差 5.0%（2,007 张）, 全连接 40 隐单元 8.1%；"
      f"拒识 12.1% 时降到 1%，全连接需拒识 19.4%")

# ------------------------------------------------- 2) 共享权重卷积层梯度核对
print()
print("=" * 68)
print("2) 共享权重卷积层的反向传播：数值差分核对")
print("=" * 68)


def im2col(x, kh, kw, stride):
    """x: (N,C,H,W) -> (N*Ho*Wo, C*kh*kw)"""
    N, C, H, W = x.shape
    Ho = (H - kh) // stride + 1
    Wo = (W - kw) // stride + 1
    cols = np.empty((N, C, kh, kw, Ho, Wo))
    for u in range(kh):
        for v in range(kw):
            cols[:, :, u, v] = x[:, :, u:u + stride * Ho:stride, v:v + stride * Wo:stride]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, -1), Ho, Wo


def conv_forward(x, k, b, stride):
    """x:(N,C,H,W) k:(F,C,kh,kw) b:(F,Ho,Wo) —— 偏置每个位置独立（1989 原文约定）"""
    cols, Ho, Wo = im2col(x, k.shape[2], k.shape[3], stride)
    N = x.shape[0]
    y = cols @ k.reshape(k.shape[0], -1).T          # (N*Ho*Wo, F)
    y = y.reshape(N, Ho, Wo, -1).transpose(0, 3, 1, 2) + b[None]
    return y, cols, Ho, Wo


def conv_backward(dy, cols, x_shape, k, stride, Ho, Wo):
    N, C, H, W = x_shape
    F = k.shape[0]
    dy2 = dy.transpose(0, 2, 3, 1).reshape(N * Ho * Wo, F)
    dk = (dy2.T @ cols).reshape(k.shape)
    db = dy.sum(axis=0)                                  # (F,Ho,Wo)
    dcols = dy2 @ k.reshape(F, -1)                       # (N*Ho*Wo, C*kh*kw)
    dcols = dcols.reshape(N, Ho, Wo, C, k.shape[2], k.shape[3]).transpose(0, 3, 4, 5, 1, 2)
    dx = np.zeros(x_shape)
    for u in range(k.shape[2]):
        for v in range(k.shape[3]):
            dx[:, :, u:u + stride * Ho:stride, v:v + stride * Wo:stride] += dcols[:, :, u, v]
    return dx, dk, db


def loss_of(x, k, b, stride, dy_w):
    y, _, _, _ = conv_forward(x, k, b, stride)
    return float((y * dy_w).sum())


N, C, H, W, F, kk, S = 2, 2, 8, 8, 3, 3, 2
x = rng.normal(size=(N, C, H, W))
k = rng.normal(size=(F, C, kk, kk))
Ho = (H - kk) // S + 1
Wo = (W - kk) // S + 1
b = rng.normal(size=(F, Ho, Wo))
y, cols, Ho, Wo = conv_forward(x, k, b, S)
dy = rng.normal(size=y.shape)
dx, dk, db = conv_backward(dy, cols, x.shape, k, S, Ho, Wo)

eps = 1e-6


def fd(fn, shape):
    g = np.zeros(shape)
    it = np.nditer(np.empty(shape), flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = fn_arr[i]
        fn_arr[i] = old + eps
        up = fn()
        fn_arr[i] = old - eps
        dn = fn()
        fn_arr[i] = old
        g[i] = (up - dn) / (2 * eps)
    return g


fn_arr = x
gx = fd(lambda: loss_of(x, k, b, S, dy), x.shape)
fn_arr = k
gk = fd(lambda: loss_of(x, k, b, S, dy), k.shape)
fn_arr = b
gb = fd(lambda: loss_of(x, k, b, S, dy), b.shape)


def relerr(a, b):
    return np.abs(a - b).max() / max(np.abs(a).max(), np.abs(b).max(), 1e-12)


print(f"卷积层: 输入 {N}x{C}x{H}x{W}, 核 {F}x{C}x{kk}x{kk}, 步长 {S} -> 输出 {Ho}x{Wo} 每图")
print(f"  dX 相对误差 {relerr(dx, gx):.2e}")
print(f"  dK 相对误差 {relerr(dk, gk):.2e}   (核权重只有一个，梯度是各位置之和)")
print(f"  dB 相对误差 {relerr(db, gb):.2e}")
# 共享 vs 不共享：同一份核在 Ho*Wo 个位置被复用，参数只有 C*kk*kk 个
print(f"  核参数 {C*kk*kk} 个，若每个位置独立需 {C*kk*kk*Ho*Wo} 个（多 {Ho*Wo} 倍）")

# ------------------------------------------------------ 3) 合成 16x16 数字训练
print()
print("=" * 68)
print("3) 合成 16x16 数字：共享权重卷积网络 vs 全连接网络")
print("=" * 68)

GLYPHS = {
    0: ["111", "101", "101", "101", "111"],
    1: ["010", "110", "010", "010", "111"],
    2: ["111", "001", "111", "100", "111"],
    3: ["111", "001", "111", "001", "111"],
    4: ["101", "101", "111", "001", "001"],
    5: ["111", "100", "111", "001", "111"],
    6: ["111", "100", "111", "101", "111"],
    7: ["111", "001", "001", "010", "010"],
    8: ["111", "101", "111", "101", "111"],
    9: ["111", "101", "111", "001", "111"],
}
GLYPH_ARR = {d: np.array([[c == "1" for c in row] for row in rows], dtype=float)
             for d, rows in GLYPHS.items()}


def make_dataset(n, seed):
    r = np.random.default_rng(seed)
    X = np.zeros((n, 1, 16, 16), dtype=np.float32)
    Y = np.full((n, 10), -1.0, dtype=np.float32)
    labels = np.zeros(n, dtype=int)
    for i in range(n):
        d = int(r.integers(10))
        s = int(r.choice([2, 3]))
        g = np.kron(GLYPH_ARR[d], np.ones((s, s)))
        h, w = g.shape
        oy = int(r.integers(0, 16 - h + 1))
        ox = int(r.integers(0, 16 - w + 1))
        canvas = np.zeros((16, 16), dtype=np.float32)
        canvas[oy:oy + h, ox:ox + w] = g
        # 轻微模糊（模拟扫描灰阶）+ 噪声
        k3 = np.ones((3, 3), dtype=np.float32) / 9.0
        pad = np.pad(canvas, 1)
        sm = sum(k3[u, v] * pad[u:u + 16, v:v + 16] for u in range(3) for v in range(3))
        canvas = 0.55 * canvas + 0.45 * sm + r.normal(0, 0.06, (16, 16)).astype(np.float32)
        canvas = np.clip(canvas, 0, 1)
        X[i, 0] = canvas * 2 - 1                     # [-1, 1]，同原论文
        Y[i, d] = 1.0
        labels[i] = d
    return X, Y, labels


Xtr, Ytr, Ltr = make_dataset(700, 1)
Xte, Yte, Lte = make_dataset(400, 2)


def softmax_ce(logits, labels):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    n = len(labels)
    loss = -np.log(p[np.arange(n), labels] + 1e-9).mean()
    return loss, p


# ---- 卷积网络: 8x(5x5, stride 2) -> 6x6 -> 2x2 平均下采样 3x3 -> FC30 -> FC10
class ConvNet:
    def __init__(self):
        self.k = rng.normal(0, 0.08, (8, 1, 5, 5)).astype(np.float64)
        self.b1 = np.zeros((8, 6, 6))
        self.w2 = rng.normal(0, 0.12, (72, 30)); self.b2 = np.zeros(30)
        self.w3 = rng.normal(0, 0.12, (30, 10)); self.b3 = np.zeros(10)

    def forward(self, x):
        y, cols, Ho, Wo = conv_forward(x, self.k, self.b1, 2)
        a1 = np.tanh(y)
        p = a1.reshape(len(x), 8, 3, 2, 3, 2).mean(axis=(3, 5))      # 2x2 平均
        h = np.tanh(p.reshape(len(x), -1) @ self.w2 + self.b2)
        out = h @ self.w3 + self.b3
        return out, (x, cols, Ho, Wo, a1, p, h)

    def backward(self, dout, cache):
        x, cols, Ho, Wo, a1, p, h = cache
        g = {}
        g["w3"] = h.T @ dout; g["b3"] = dout.sum(0)
        dh = (dout @ self.w3.T) * (1 - h ** 2)
        g["w2"] = p.reshape(len(x), -1).T @ dh; g["b2"] = dh.sum(0)
        dp = (dh @ self.w2.T).reshape(len(x), 8, 3, 3)
        da1 = np.repeat(np.repeat(dp, 2, axis=2), 2, axis=3) / 4.0
        dy = da1 * (1 - a1 ** 2)
        dx, dk, db = conv_backward(dy, cols, x.shape, self.k, 2, Ho, Wo)
        g["k"] = dk; g["b1"] = db
        return g

    def params(self):
        return [self.k, self.b1, self.w2, self.b2, self.w3, self.b3]

    def nparams(self):
        return sum(p.size for p in self.params())


# ---- 全连接网络: 256 -> 40 -> 10（原论文的对照配置）
class FCN:
    def __init__(self):
        self.w1 = rng.normal(0, 0.08, (256, 40)); self.b1 = np.zeros(40)
        self.w2 = rng.normal(0, 0.12, (40, 10)); self.b2 = np.zeros(10)

    def forward(self, x):
        xf = x.reshape(len(x), -1)
        h = np.tanh(xf @ self.w1 + self.b1)
        return h @ self.w2 + self.b2, (xf, h)

    def backward(self, dout, cache):
        xf, h = cache
        g = {}
        g["w2"] = h.T @ dout; g["b2"] = dout.sum(0)
        dh = (dout @ self.w2.T) * (1 - h ** 2)
        g["w1"] = xf.T @ dh; g["b1"] = dh.sum(0)
        return g

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def nparams(self):
        return sum(p.size for p in self.params())


def train(model, Xtr, Ytr, Ltr, Xte, Lte, epochs=40, bs=32, lr=0.25):
    names = ["k", "b1", "w2", "b2", "w3", "b3"] if isinstance(model, ConvNet) else ["w1", "b1", "w2", "b2"]
    vel = {n: np.zeros_like(p) for n, p in zip(names, model.params())}
    n = len(Xtr)
    for ep in range(epochs):
        idx = np.random.default_rng(100 + ep).permutation(n)
        for s in range(0, n, bs):
            j = idx[s:s + bs]
            out, cache = model.forward(Xtr[j])
            _, prob = softmax_ce(out, Ltr[j])
            dout = prob.copy()
            dout[np.arange(len(j)), Ltr[j]] -= 1
            g = model.backward(dout / len(j), cache)
            for nm, p in zip(names, model.params()):
                vel[nm] = 0.9 * vel[nm] - lr * g[nm]
                p += vel[nm]
    out, _ = model.forward(Xte)
    pred = out.argmax(1)
    out_tr, _ = model.forward(Xtr)
    return float((pred == Lte).mean()), float((out_tr.argmax(1) == Ltr).mean())


conv = ConvNet()
fc = FCN()
print(f"卷积网络参数 {conv.nparams():,}（8x5x5 核 + 8*36 个位置偏置 + 72*30 + 30*10 及其偏置）")
print(f"全连接网络参数 {fc.nparams():,}（256*40 + 40 + 40*10 + 10）")
print(f"训练集 700 张 / 测试集 400 张，合成字体 3x5 点阵随机缩放 (2x/3x) + 随机位移 + 模糊 + 噪声")
acc_c, tr_c = train(conv, Xtr, Ytr, Ltr, Xte, Lte, epochs=60, lr=0.1)
acc_f, tr_f = train(fc, Xtr, Ytr, Ltr, Xte, Lte, epochs=60, lr=0.1)
print(f"同配置（lr=0.1, 60 轮）")
print(f"  卷积网络   测试准确率 {acc_c*100:5.1f}%  训练准确率 {tr_c*100:5.1f}%  参数 {conv.nparams():,}")
print(f"  全连接网络 测试准确率 {acc_f*100:5.1f}%  训练准确率 {tr_f*100:5.1f}%  参数 {fc.nparams():,}")
best = 0.0
for lr, ep in [(0.05, 100), (0.02, 150)]:
    m = FCN()
    a, _ = train(m, Xtr, Ytr, Ltr, Xte, Lte, epochs=ep, lr=lr)
    best = max(best, a)
print(f"  全连接换学习率/加轮次的最好一次: 测试准确率 {best*100:5.1f}%")

# 平移鲁棒性：把测试图整体平移 3 像素再看
def shift(X, dy, dx):
    out = np.full_like(X, -1.0)
    ys = slice(max(dy, 0), 16 + min(dy, 0)); xs = slice(max(dx, 0), 16 + min(dx, 0))
    yd = slice(max(-dy, 0), 16 - max(dy, 0)); xd = slice(max(-dx, 0), 16 - max(dx, 0))
    out[:, :, yd, xd] = X[:, :, ys, xs]
    return out


Xsh = shift(Xte, 3, 0)
pc = conv.forward(Xsh)[0].argmax(1)
pf = fc.forward(Xsh)[0].argmax(1)
print(f"测试集整体下移 3 像素后: 卷积 {100*(pc==Lte).mean():5.1f}%   全连接 {100*(pf==Lte).mean():5.1f}%")
print()
print("注：数据是本地合成的点阵字体，不是 USPS 原数据集（原文 9,298 张已无从获取，")
print("    Karpathy 2022 年的复现也用 MNIST 降采样替代）。本段只对比两种结构在同一数据上的差别。")
