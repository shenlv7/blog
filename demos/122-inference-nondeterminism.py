"""122 · 同一份权重跑两遍能差多少：浮点归约顺序 vs 舍入精度的误差预算

纯 numpy、CPU、随机初始化的玩具 8 层 transformer（d=128 / 4 头 / 256 token / 词表 32000）。
不是真实 LLM 实测：权重没训练过，top-2 gap 分布因此只代表这张随机网。

A 归约顺序：split-K（2/8/32 路）改写 matmul 的累加顺序，数学等价
B 单点积误差定律：逐项 / 8 路 / 成对，对 fp64 真值
C 深度：2→64 层，同一 1e-7 相对扰动被放大多少
D 精度：bf16 / fp16 存权重 vs 存激活，各差多少
E 剂量响应：注入相对噪声 eps，翻转率 vs top-2 gap 预测
"""
import numpy as np, time

T0 = time.time()
rng = np.random.default_rng(20261224)
V, D, H, T = 32000, 128, 4, 256

# ---------------- 精度模拟 ----------------
def to_bf16(a):
    i = np.asarray(a, np.float32).view(np.int32)
    r = i + 0x7FFF + ((i >> 16) & 1)
    return (r & np.int32(~0xFFFF)).view(np.float32)

def to_fp16(a):
    return np.asarray(a, np.float16).astype(np.float32)

def mm_chunk(A, B, c):
    """split-K：沿 K 切 c 段各做一次 fp32 matmul 再相加（数学等价、顺序不同）"""
    K = A.shape[-1]
    step = (K + c - 1) // c
    out = None
    for s in range(0, K, step):
        p = A[..., s:s + step] @ B[s:s + step]
        out = p if out is None else out + p
    return out

def layernorm(x, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(x.var(-1, keepdims=True) + eps)

def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)

class Net:
    def __init__(self, layers, seed=5):
        r = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(D)
        self.blocks = [[(r.standard_normal((D, 3 * D)) * s).astype(np.float32),
                        (r.standard_normal((D, D)) * s).astype(np.float32),
                        (r.standard_normal((D, 4 * D)) * s).astype(np.float32),
                        (r.standard_normal((4 * D, D)) * s).astype(np.float32)]
                       for _ in range(layers)]
        self.Wout = (r.standard_normal((D, V)) / np.sqrt(D)).astype(np.float32)

    def forward(self, x, mm=np.matmul, qw=None, qa=None):
        blocks = [[qw(w) if qw else w for w in b] for b in self.blocks]
        Wout = qw(self.Wout) if qw else self.Wout
        for Wqkv, Wo, W1, W2 in blocks:
            h = layernorm(x)
            if qa: h = qa(h)
            q, k, v = np.split(mm(h, Wqkv), 3, axis=-1)
            hd = D // H; sh = (1, T, H, hd)
            q = q.reshape(sh).transpose(0, 2, 1, 3)
            k = k.reshape(sh).transpose(0, 2, 1, 3)
            v = v.reshape(sh).transpose(0, 2, 1, 3)
            att = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd))
            o = (att @ v).transpose(0, 2, 1, 3).reshape(1, T, D)
            if qa: o = qa(o)
            x = x + mm(o, Wo)
            h2 = layernorm(x)
            if qa: h2 = qa(h2)
            x = x + mm(np.maximum(mm(h2, W1), 0), W2)
        h = layernorm(x)
        if qa: h = qa(h)
        return mm(h, Wout)[0]

x0 = rng.standard_normal((1, T, D)).astype(np.float32)
net8 = Net(8)
base = net8.forward(x0)
gap_sorted = np.sort(base, axis=-1)
gap = gap_sorted[:, -1] - gap_sorted[:, -2]
top1 = base.argmax(-1)

def report(name, lg):
    d = np.abs(lg - base)
    flips = (lg.argmax(-1) != top1).sum()
    print(f"{name:26s} max|d|={d.max():.3e}  mean|d|={d.mean():.3e}  翻转={flips}/{T}")

print("=== A. 归约顺序（同一输入、同一权重，只改累加顺序）===")
report("BLAS 基准", base)
for c in (2, 8, 32):
    report(f"split-K {c:2d} 路", net8.forward(x0, mm=lambda A, B, c=c: mm_chunk(A, B, c)))
print("\n--- 单个点积：绝对误差 / 真值，RMS（真值用 fp64）---")
for d in (256, 1024, 4096):
    n_tr = 60 if d < 4096 else 20
    e = {k: [] for k in ("逐项", "8路", "成对")}
    for _ in range(n_tr):
        a = rng.standard_normal(d).astype(np.float32)                  # 激活 O(1)
        b = (rng.standard_normal(d) / np.sqrt(d)).astype(np.float32)   # 权重列范数 = 1
        truth = float(a.astype(np.float64) @ b.astype(np.float64))
        s = np.float32(0.0)
        for i in range(d):
            s = np.float32(s + np.float32(a[i] * b[i]))
        e["逐项"].append(abs(float(s) - truth) / abs(truth))
        e["8路"].append(abs(float(mm_chunk(a[None, :], b[:, None], 8)[0, 0]) - truth) / abs(truth))
        p = a * b
        while p.size > 1:
            if p.size % 2:
                p = np.append(p, np.float32(0))
            p = p[0::2] + p[1::2]
        e["成对"].append(abs(float(p[0]) - truth) / abs(truth))
    print(f"d={d:5d}  " + "  ".join(f"{k}={np.sqrt(np.mean(np.square(v))):.2e}" for k, v in e.items()))

print("\n=== B. 深度：同一 1e-7 相对扰动 ===")
def run(h, net):
    for Wqkv, Wo, W1, W2 in net.blocks:
        q, k, v = np.split(layernorm(h) @ Wqkv, 3, axis=-1)
        hd = D // H; sh = (1, T, H, hd)
        q = q.reshape(sh).transpose(0, 2, 1, 3); k = k.reshape(sh).transpose(0, 2, 1, 3); v = v.reshape(sh).transpose(0, 2, 1, 3)
        att = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd))
        o = (att @ v).transpose(0, 2, 1, 3).reshape(1, T, D)
        h = h + o @ Wo
        h = h + np.maximum(layernorm(h) @ W1, 0) @ W2
    return layernorm(h) @ net.Wout

noise = (rng.standard_normal(x0.shape) * np.float32(1e-7 * np.abs(x0).mean())).astype(np.float32)
x1 = (x0 + noise).astype(np.float32)
d_in = float(np.abs(x1 - x0).max())
for L in (2, 4, 8, 16, 32, 64):
    net = Net(L)
    dl = float(np.abs(run(x1, net)[0] - run(x0, net)[0]).max())
    print(f"L={L:3d}  输入 max|dh|={d_in:.2e}  logit max|d|={dl:.2e}  放大={dl/d_in:.1f}x")

print("\n=== C. 精度账：bf16 / fp16 ===")
report("bf16 只存权重", net8.forward(x0, qw=to_bf16))
report("bf16 只存激活", net8.forward(x0, qa=to_bf16))
report("bf16 权重+激活", net8.forward(x0, qw=to_bf16, qa=to_bf16))
report("fp16 只存权重", net8.forward(x0, qw=to_fp16))
report("fp16 权重+激活", net8.forward(x0, qw=to_fp16, qa=to_fp16))

print("\n=== D. 剂量响应：噪声 eps → logit 差 → 翻转 ===")
print("top-2 gap 分位: min=%.4f p1=%.4f p5=%.4f p25=%.4f p50=%.4f" % tuple(np.percentile(gap, [0, 1, 5, 25, 50])))
sec = np.argsort(base, axis=-1)[:, -2:]   # 每个位置的 top-1 / top-2 列号
t1, t2 = sec[:, 1], sec[:, 0]
for eps in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2):
    flips = 0; pred = 0.0; dmax = 0.0
    for _ in range(10):
        nz = (rng.standard_normal(x0.shape) * np.float32(eps * np.abs(x0).mean())).astype(np.float32)
        lg = net8.forward((x0 + nz).astype(np.float32))
        flips += int((lg.argmax(-1) != top1).sum())
        d = lg - base
        dm = np.abs(d).max(-1)                                   # 该位置任意 logit 的最大差
        dpair = np.abs(d[np.arange(T), t1] - d[np.arange(T), t2])  # top-1 与 top-2 的差被改了多少
        pred += float((dpair > gap).mean())
        dmax = max(dmax, float(dm.max()))
    print(f"eps={eps:.0e}  logit max|d|={dmax:.2e}  实测翻转率={flips/(10*T):.4f}  预测 P(|d1-d2|>gap)={pred/10:.4f}")

print(f"\n耗时 {time.time()-T0:.1f}s")
