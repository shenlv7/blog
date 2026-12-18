"""116 · 宽度 32→256：标准参数化下最优学习率漂移，μP 下不动

纯 numpy，合成二分类（20 维两簇），两层 MLP，Adam。
对照 SP（同一 lr 给所有层）vs μP（隐藏层 lr 不变，输出层 lr 按 W0/width 缩）。
这不是 LLM 实测，是宽度缩放规律的数值验证。
"""
import numpy as np

D, NTR, NTE = 20, 20000, 2000
WIDTHS = [32, 64, 128, 256, 512]
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
STEPS, BS, NSEED = 100, 128, 5
SEEDS = list(range(NSEED))


def make_data():
    rng = np.random.default_rng(0)
    mu = np.zeros(D); mu[: D // 2] = 0.26          # ||mu|| = 0.4*sqrt(10) ≈ 1.26，贝叶斯上限 89.7%
    Xtr = np.vstack([rng.normal(size=(NTR // 2, D)) + mu,
                     rng.normal(size=(NTR // 2, D)) - mu]).astype(np.float32)
    ytr = np.array([0] * (NTR // 2) + [1] * (NTR // 2))
    Xte = np.vstack([rng.normal(size=(NTE // 2, D)) + mu,
                     rng.normal(size=(NTE // 2, D)) - mu]).astype(np.float32)
    yte = np.array([0] * (NTE // 2) + [1] * (NTE // 2))
    return Xtr, ytr, Xte, yte


def run(width, lr, seed, mode):
    rng = np.random.default_rng(seed)
    W1 = (rng.normal(size=(D, width)) * np.sqrt(2.0 / D)).astype(np.float32)
    W2 = (rng.normal(size=(width, 2)) * np.sqrt(1.0 / width)).astype(np.float32)
    b1 = np.zeros(width, np.float32); b2 = np.zeros(2, np.float32)
    lr1 = lr
    expo = {"SP": 0.0, "mup_half": 0.5, "mup": 1.0}[mode]
    lr2 = lr * (WIDTHS[0] / width) ** expo
    ps = [W1, b1, W2, b2]
    lrs = [lr1, lr1, lr2, lr2]
    m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0
    for _ in range(STEPS):
        bi = rng.integers(0, NTR, BS)
        x, yb = Xtr[bi], ytr[bi]
        h1 = x @ W1 + b1; r1 = np.maximum(h1, 0)
        lg = r1 @ W2 + b2; lg -= lg.max(1, keepdims=True)
        pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
        pr[np.arange(BS), yb] -= 1; pr /= BS
        gW2 = r1.T @ pr; gb2 = pr.sum(0)
        gh = pr @ W2.T * (h1 > 0); gW1 = x.T @ gh; gb1 = gh.sum(0)
        t += 1
        for k, (p, g) in enumerate(zip(ps, [gW1, gb1, gW2, gb2])):
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            p -= lrs[k] * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    def eval_ce(X, y):
        h = np.maximum(X @ W1 + b1, 0); lg = h @ W2 + b2
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()), float((lg.argmax(1) == y).mean())
    trl, _ = eval_ce(Xtr, ytr); tel, tea = eval_ce(Xte, yte)
    return trl, tel, tea


Xtr, ytr, Xte, yte = make_data()
print("width, mode, best_lr, test_loss@best, test_acc@best, test_loss@max")
best = {}
for mode in ("SP", "mup_half", "mup"):
    for w in WIDTHS:
        res = []
        for lr in LRS:
            vals = np.array([run(w, lr, s, mode) for s in SEEDS])
            res.append((lr, *vals.mean(0)))
        ok = [r for r in res if np.isfinite(r[1]) and r[1] < 5.0]
        b = min(ok, key=lambda r: r[2]) if ok else res[-1]
        best[(mode, w)] = b
        print(f"{w:4d} {mode:9s} {b[0]:8.1e} {b[2]:8.4f} {b[3]:8.4f}")
        for lr, trl, tel, tea in res:
            print(f"      lr={lr:7.1e} train={trl:8.4f} test={tel:8.4f} acc={tea:8.4f}")

print("\n--- 拿宽度 32 调出的 lr 直接搬去宽度 256 ---")
for mode in ("SP", "mup_half", "mup"):
    lr32 = best[(mode, 32)][0]
    rows = [run(256, lr32, s, mode) for s in SEEDS]
    tel = np.mean([r[1] for r in rows]); tea = np.mean([r[2] for r in rows])
    b256 = best[(mode, 256)]
    print(f"{mode:3s} lr32={lr32:.1e} -> 256: test={tel:.4f} acc={tea:.4f} | 该宽度自己的最优 test={b256[2]:.4f} acc={b256[3]:.4f} (lr={b256[0]:.1e})")


# ---------- 机制：一步 Adam 之后 logits 的移动幅度 ----------
def one_step_dlogit(width, lr, seed, mode):
    rng = np.random.default_rng(seed)
    W1 = (rng.normal(size=(D, width)) * np.sqrt(2.0 / D)).astype(np.float32)
    W2 = (rng.normal(size=(width, 2)) * np.sqrt(1.0 / width)).astype(np.float32)
    b1 = np.zeros(width, np.float32); b2 = np.zeros(2, np.float32)
    expo = {"SP": 0.0, "mup_half": 0.5, "mup": 1.0}[mode]
    lr2 = lr * (WIDTHS[0] / width) ** expo
    x, yb = Xtr[:BS], ytr[:BS]
    h1 = x @ W1 + b1; r1 = np.maximum(h1, 0)
    lg = r1 @ W2 + b2; lg -= lg.max(1, keepdims=True)
    pr = np.exp(lg); pr /= pr.sum(1, keepdims=True)
    pr[np.arange(BS), yb] -= 1; pr /= BS
    gW2 = r1.T @ pr; gb2 = pr.sum(0)
    gh = pr @ W2.T * (h1 > 0); gW1 = x.T @ gh; gb1 = gh.sum(0)
    # 第 1 步 Adam：偏差校正后 m/√v = sign(g)，所以更新量就是 lr（与梯度大小无关）
    W1n = W1 - lr * np.sign(gW1); b1n = b1 - lr * np.sign(gb1)
    W2n = W2 - lr2 * np.sign(gW2); b2n = b2 - lr2 * np.sign(gb2)
    l0 = np.maximum(Xte @ W1 + b1, 0) @ W2 + b2
    l1 = np.maximum(Xte @ W1n + b1n, 0) @ W2n + b2n
    return float(np.sqrt(((l1 - l0) ** 2).mean()))


print("\n--- 一步 Adam（lr=1e-3）后测试集 logits 的 RMS 变化 ---")
for w in WIDTHS:
    sp = np.mean([one_step_dlogit(w, 1e-3, s, "SP") for s in SEEDS])
    mu = np.mean([one_step_dlogit(w, 1e-3, s, "mup") for s in SEEDS])
    print(f"width={w:4d}  SP={sp:.5f}  mup={mu:.5f}  SP/mup={sp/mu:.2f}")
