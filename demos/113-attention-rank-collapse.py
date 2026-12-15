#!/usr/bin/env python3
"""113 — 纯注意力堆叠的秩塌缩（rank collapse）

实验全部是 numpy 随机初始化前向/数值梯度，不训练、不需 GPU：
1. 五种堆叠方式的有效秩随深度变化（N=64 token，D=32，4 头，5 个种子）。
2. 残差分支 α=1 vs α=1/sqrt(L)（Pre-LN，L=32）的 token 间平均余弦。
3. 塌缩后的梯度：沿随机方向做中心差分，比较 Wq/Wk 与 Wv 的损失敏感度。
"""
import numpy as np

N, D, H = 64, 32, 4
SEEDS = 5


def layer_norm(x, eps=1e-5):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps)


def init_layer(r):
    dh = D // H
    return dict(Wq=[r.normal(0, 1 / np.sqrt(D), (D, dh)) for _ in range(H)],
                Wk=[r.normal(0, 1 / np.sqrt(D), (D, dh)) for _ in range(H)],
                Wv=[r.normal(0, 1 / np.sqrt(D), (D, dh)) for _ in range(H)],
                Wo=r.normal(0, 1 / np.sqrt(D), (D, D)))


def attn(x, p):
    dh = D // H
    outs = []
    for h in range(H):
        s = (x @ p['Wq'][h]) @ (x @ p['Wk'][h]).T / np.sqrt(dh)
        s = s - s.max(1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(1, keepdims=True)
        outs.append(a @ (x @ p['Wv'][h]))
    return np.concatenate(outs, 1) @ p['Wo']


def metrics(x):
    xc = x - x.mean(0, keepdims=True)
    sv = np.linalg.svd(xc, compute_uv=False)
    stable_rank = float((sv ** 2).sum() / (sv[0] ** 2 + 1e-15))
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    C = xn @ xn.T
    rho = float(C[~np.eye(len(x), dtype=bool)].mean())
    return stable_rank, rho


def stack(kind, seed, L=16, alpha=1.0):
    r = np.random.default_rng(seed)
    x = r.normal(0, 1, (N, D))
    ps = [init_layer(r) for _ in range(L)]
    hist = {}
    for li, p in enumerate(ps, 1):
        if kind == 'pure':
            x = attn(x, p)
        elif kind == 'ln_only':
            x = layer_norm(attn(x, p))
        elif kind == 'res_only':
            x = x + attn(x, p)
        elif kind == 'preln':
            x = x + alpha * attn(layer_norm(x), p)
        if li in (1, 2, 4, 8, 16):
            hist[li] = metrics(x)
    return hist


def scaling_test(seed, L=32):
    """Pre-LN 残差分支：α=1 vs α=1/sqrt(L)。"""
    r = np.random.default_rng(seed)
    x0 = r.normal(0, 1, (N, D))
    ps = [init_layer(r) for _ in range(L)]
    out = {}
    for name, alpha in [('alpha=1', 1.0), ('alpha=1/sqrt(L)', 1 / np.sqrt(L))]:
        x = x0.copy()
        hist = {}
        for li, p in enumerate(ps, 1):
            x = x + alpha * attn(layer_norm(x), p)
            if li in (1, 4, 8, 16, 32):
                hist[li] = metrics(x)
        out[name] = hist
    return out


def loss_after(x, ps, kind):
    for p in ps:
        if kind == 'pure':
            x = attn(x, p)
        else:
            x = x + attn(layer_norm(x), p)
    # 简单标量损失：让每个 token 的第一维和一固定随机目标对齐
    return float((x ** 2).sum())


def probe_grad(seed, L):
    """有限差分估计：纯注意力塌缩后，loss 对 Wq/Wk/Wv 的敏感度。"""
    r = np.random.default_rng(seed)
    x = r.normal(0, 1, (N, D))
    ps = [init_layer(r) for _ in range(L)]
    eps = 1e-4
    res = {}
    for key in ['Wq', 'Wk', 'Wv']:
        cur = ps[-1][key][0]
        d = r.normal(0, 1, cur.shape)
        d /= np.linalg.norm(d)
        ps[-1][key][0] = cur + eps * d
        lp = loss_after(x, ps, 'pure')
        ps[-1][key][0] = cur - eps * d
        lm = loss_after(x, ps, 'pure')
        ps[-1][key][0] = cur
        res[key] = abs(lp - lm) / (2 * eps)
    return res


if __name__ == '__main__':
    print('=== 1. 堆叠方式 × 深度（5 seeds 均值）===')
    init = [metrics(np.random.default_rng(s).normal(0, 1, (N, D))) for s in range(SEEDS)]
    print(f"init: stable_rank={np.mean([x[0] for x in init]):.2f}  rho={np.mean([x[1] for x in init]):+.4f}")
    for kind in ['pure', 'ln_only', 'res_only', 'preln']:
        hs = [stack(kind, s) for s in range(SEEDS)]
        print(kind)
        for li in (1, 2, 4, 8, 16):
            sr = np.mean([h[li][0] for h in hs])
            rh = np.mean([h[li][1] for h in hs])
            print(f'  L={li:2d}  stable_rank={sr:6.2f}  rho={rh:+.4f}')

    print('\n=== 2. 残差缩放（Pre-LN, L=32, 5 seeds）===')
    for name in ['alpha=1', 'alpha=1/sqrt(L)']:
        hs = [scaling_test(s) for s in range(SEEDS)]
        print(name)
        for li in (1, 4, 8, 16, 32):
            sr = np.mean([h[name][li][0] for h in hs])
            rh = np.mean([h[name][li][1] for h in hs])
            print(f'  L={li:2d}  stable_rank={sr:6.2f}  rho={rh:+.4f}')

    print('\n=== 3. 塌缩后的梯度敏感度（|dL/dW|，随机方向，3 seeds）===')
    for L in (1, 2, 4):
        rs = [probe_grad(s, L) for s in range(3)]
        print(f'  pure L={L}: ' + '  '.join(
            f'{k}={np.mean([x[k] for x in rs]):.2e}' for k in ['Wq', 'Wk', 'Wv']))
