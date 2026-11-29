#!/usr/bin/env python3
"""97 | 滑动窗口注意力的感受野：用随机权重的真注意力验证 L*W 这条公式

不训练、不下载模型。四件事：
1. 布尔可达性传播，验证「L 层、窗口 W 的感受野 = L*W」；
2. 用真 attention（numpy，随机权重）做扰动测试：边界外相对变化恒为 0，
   边界内立刻非零 —— 公式给出的阈值是锋利的；
3. 全局 token：加 2 个槽位，任意距离只需 2 层；
4. KV cache 与注意力打分的账本。
"""
import numpy as np

rng = np.random.default_rng(0)
D, H, NL = 64, 2, 4
HD = D // H


# ---------- 1. 布尔可达性：公式的精确检验 ----------
def reach_matrix(n, W, L):
    """reach[t, j]: 顶层位置 t 能否（直接或经中间层）看到源 token j。"""
    reach = np.zeros((n, n), dtype=bool)
    for j in range(n):
        reach[j, max(0, j - W): j + 1] = True   # 第 1 层窗口含 i-W..i，共 W+1 个 key
    for _ in range(L - 1):
        new = np.zeros_like(reach)
        for t in range(n):
            new[t] = reach[max(0, t - W): t + 1].any(axis=0)
        reach = new
    return reach


def leftmost(t, W, L):
    r = reach_matrix(t + 1, W, L)
    return int(np.flatnonzero(r[t])[0])


print("== 1. 可达性 vs 公式 L*W ==")
print(f"{'W':>3} {'L':>2} {'n':>3} {'实测最早可见':>10} {'公式 t-L*W':>10} {'一致':>4}")
for W, L, n in [(1, 3, 10), (2, 3, 12), (3, 4, 20), (5, 2, 16), (7, 5, 40)]:
    t, got, pred = n - 1, leftmost(n - 1, W, L), max(0, (n - 1) - L * W)
    print(f"{W:>3} {L:>2} {n:>3} {got:>10} {pred:>10} {str(got == pred):>4}")

# ---------- 2. 真注意力 + 扰动测试 ----------
def build_mask(n, W, glob):
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    m = (j <= i) & (i - j <= W)
    if glob:
        m = m | (j < glob) | ((i < glob) & (j <= i))   # 全局槽看所有、被所有看
    return m


def layer_weights(scale=1.0):
    return [tuple(rng.normal(0, scale / np.sqrt(D), (D, D)) for _ in range(4))
            for _ in range(NL)]


def forward(x, mask, weights, L):
    """NL 层 attention + 残差，返回每层结束时的最后一个位置。"""
    outs, h = [], x
    for Wq, Wk, Wv, Wo in weights[:L]:
        y = np.zeros_like(h)
        for h_i in range(H):
            sl = slice(h_i * HD, (h_i + 1) * HD)
            q, k, v = h @ Wq[:, sl], h @ Wk[:, sl], h @ Wv[:, sl]
            s = q @ k.T / np.sqrt(HD)
            s = np.where(mask, s, -np.inf)
            s = s - s.max(axis=1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(axis=1, keepdims=True)
            y[:, sl] = p @ v
        h = h + y @ Wo
        outs.append(h[-1].copy())
    return outs


def drel(n, W, L, glob=0, seed=1):
    """扰动 token 0 后，第 L 层最后一个位置的相对变化量。"""
    global rng
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, D)).astype(np.float32)
    weights = layer_weights()
    mask = build_mask(n, W, glob)
    base = forward(x, mask, weights, L)[L - 1]
    x2 = x.copy()
    x2[0] += 5.0
    pert = forward(x2, mask, weights, L)[L - 1]
    return float(np.linalg.norm(base - pert) / np.linalg.norm(base))


N = 2048
print(f"\n== 2. 扰动测试（n={N}, 0→{N-1} 距离 {N-1}, 扰动=token0 +5σ, 随机权重）==")
print(f"{'W':>5} {'L':>2} {'L*W':>6} {'公式预测':>6} {'实测 ||Δy||/||y||':>18}")
for W, L in [(128, 4), (256, 4), (511, 4), (512, 4), (683, 3), (1023, 2), (1024, 2),
             (2047, 1), (2048, 1)]:
    print(f"{W:>5} {L:>2} {L*W:>6} {'可达' if L*W >= N-1 else '不可达':>6} {drel(N, W, L):>18.3e}")

print(f"\n== 3. 全局 token：G=2 个槽位，任意距离 2 层就够 ==")
print(f"{'W':>5} {'L':>2} {'G':>2} {'实测 ||Δy||/||y||':>18}")
for W, L, g in [(128, 1, 0), (128, 1, 2), (128, 2, 0), (128, 2, 2)]:
    print(f"{W:>5} {L:>2} {g:>2} {drel(N, W, L, g):>18.3e}")

# ---------- 4. 账本 ----------
LAYERS_, KVH, HDIM, BYTES = 32, 8, 128, 2       # Mistral-7B 几何，fp16
per_tok = LAYERS_ * 2 * KVH * HDIM * BYTES      # K 和 V
W = 4096
print("\n== 4. Mistral-7B 几何（32 层 / 8 KV 头 / head_dim 128 / fp16）==")
print(f"每 token KV = {per_tok/1024:.0f} KiB = {per_tok/1024/1024:.2f} MiB")
print(f"{'上下文':>7} {'全量 KV':>10} {'SWA KV':>9} {'倍':>5} {'全量打分':>10} {'SWA 打分':>10}")
for n in [4096, 32768, 131072]:
    full, swa = n * per_tok, min(n, W) * per_tok
    fs = n * (n + 1) / 2
    ss = (n - W) * (W + 1) + (W + 1) * (W + 2) / 2
    print(f"{n:>7} {full/2**30:>8.1f}GB {swa/2**30:>7.1f}GB {full/swa:>5.1f} "
          f"{fs:>10.2e} {ss:>10.2e}")
bw = 3.35e12
for n in [4096, 131072]:
    print(f"n={n}: 每步读 KV {n*per_tok/2**30:.2f} GiB → {n*per_tok/bw*1e3:.2f} ms 全量 / "
          f"{min(n,W)*per_tok/bw*1e3:.2f} ms SWA @3.35TB/s")

print("\n== 5. 跨到训练上下文要几层 ==")
for name, L, w, ctx in [("Mistral-7B", 32, 4096, 8192),
                        ("Gemma-2 27B", 46, 4096, 8192)]:
    print(f"{name}: L={L}, W={w} → 理论上限 {L*w:,}；训练上下文 {ctx}；"
          f"覆盖 {ctx} 只需 {-(-ctx//w)} 层")
