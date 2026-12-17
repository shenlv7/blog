"""115 · 标签噪声：模型先学规律、再背噪声（纯 numpy，合成二分类，非 LLM 实测）
用法: python3 115-label-noise-memorization.py
"""
import numpy as np

D, H = 20, 64
N_TR, N_TE, NOISE = 2000, 4000, 0.20
STEPS, BS, LR = 6000, 128, 3e-3
EARLY = 200


def make_data(seed):
    rng = np.random.default_rng(seed)
    mu = np.zeros(D); mu[:D // 2] = 1.1
    Xtr = np.vstack([rng.normal(size=(N_TR // 2, D)) + mu,
                     rng.normal(size=(N_TR // 2, D)) - mu]).astype(np.float32)
    ytr = np.array([0] * (N_TR // 2) + [1] * (N_TR // 2))
    Xte = np.vstack([rng.normal(size=(N_TE // 2, D)) + mu,
                     rng.normal(size=(N_TE // 2, D)) - mu]).astype(np.float32)
    yte = np.array([0] * (N_TE // 2) + [1] * (N_TE // 2))
    flip = rng.random(N_TR) < NOISE          # 20% 标签被翻转
    yn = ytr.copy(); yn[flip] ^= 1
    return Xtr, yn, flip, Xte, yte


def auc(scores, labels):
    """labels=1 为正类，返回 P(score_pos > score_neg)。"""
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(labels.sum()); n0 = len(labels) - n1
    return (ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def train(seed, X, y, flip, Xte, yte, steps=STEPS, snapshot=EARLY):
    """2 层 MLP + Adam。flip 只用来统计干净/噪声两个子集的指标。"""
    rng = np.random.default_rng(seed + 777)
    W1 = (rng.normal(size=(D, H)) * np.sqrt(2 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(size=(H, 2)) * np.sqrt(2 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    ps = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]
    t = 0
    out = {}

    def logits(Xa):
        return np.maximum(Xa @ W1 + b1, 0) @ W2 + b2

    def stats(Xa, ya, f):
        lg = logits(Xa); lg = lg - lg.max(1, keepdims=True)
        p = np.exp(lg); p = p / p.sum(1, keepdims=True)
        loss = -np.log(p[np.arange(len(ya)), ya] + 1e-12)
        acc = (lg.argmax(1) == ya)
        return dict(loss=loss, acc=acc, loss_clean=float(loss[~f].mean()),
                    loss_noisy=float(loss[f].mean()),
                    acc_clean=float(acc[~f].mean()), acc_noisy=float(acc[f].mean()))

    for step in range(1, steps + 1):
        bi = rng.integers(0, len(X), BS)
        x, yb = X[bi], y[bi]
        h1 = x @ W1 + b1; r1 = np.maximum(h1, 0)
        lg = r1 @ W2 + b2; lg = lg - lg.max(1, keepdims=True)
        pr = np.exp(lg); pr = pr / pr.sum(1, keepdims=True)
        pr[np.arange(BS), yb] -= 1; pr /= BS
        gW2 = r1.T @ pr; gb2 = pr.sum(0)
        gh = pr @ W2.T * (h1 > 0)
        gW1 = x.T @ gh; gb1 = gh.sum(0)
        t += 1
        for k, (p, g) in enumerate(zip(ps, [gW1, gb1, gW2, gb2])):
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            p -= LR * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if step in (snapshot, steps):
            s = stats(X, y, flip)
            s["test"] = float((logits(Xte).argmax(1) == yte).mean())
            out["early" if step == snapshot else "late"] = s
    return out


def main():
    rows = []
    for seed in range(5):
        Xtr, yn, flip, Xte, yte = make_data(seed)
        r = train(seed, Xtr, yn, flip, Xte, yte)
        e, l = r["early"], r["late"]
        # 用 loss 当分数识别「标签被翻转的样本」，随机水平 0.5
        early_auc = auc(e["loss"], flip.astype(int))
        late_auc = auc(l["loss"], flip.astype(int))
        # 早期筛：丢掉当前 loss 最高的 19%，再在剩下来的样本上从零重训
        thr = np.quantile(e["loss"], 0.81)
        keep = e["loss"] <= thr
        dn = int((~keep & flip).sum()); dc = int((~keep & ~flip).sum())
        rf = train(seed + 100, Xtr[keep], yn[keep], flip[keep], Xte, yte)
        # 晚期筛：同样丢 19%，但用的是 6000 步收敛后的 loss
        thr2 = np.quantile(l["loss"], 0.81)
        keep2 = l["loss"] <= thr2
        dn2 = int((~keep2 & flip).sum()); dc2 = int((~keep2 & ~flip).sum())
        rf2 = train(seed + 200, Xtr[keep2], yn[keep2], flip[keep2], Xte, yte)
        rows.append([seed, e["test"], l["test"], e["acc_noisy"], l["acc_noisy"],
                     e["loss_clean"], e["loss_noisy"], l["loss_clean"], l["loss_noisy"],
                     early_auc, late_auc, dn, dc, rf["late"]["test"], dn2, dc2, rf2["late"]["test"]])
        print(f"seed {seed}: test {e['test']:.4f}->{l['test']:.4f} | noisy-acc {e['acc_noisy']:.3f}->{l['acc_noisy']:.3f} | "
              f"AUC {early_auc:.3f}->{late_auc:.3f} | "
              f"early-filter drop {dn}/400 noise {dc} clean -> {rf['late']['test']:.4f} | "
              f"late-filter drop {dn2}/400 noise {dc2} clean -> {rf2['late']['test']:.4f}")
    a = np.array(rows, float)
    f = lambda c: f"{a[:, c].mean():.4f}"
    print("\n=== 5 seeds mean ===")
    print(f"test@{EARLY} {f(1)}  ->  test@{STEPS} {f(2)}")
    print(f"noisy-subset acc: {f(3)} -> {f(4)}")
    print(f"loss clean/noisy: {f(5)}/{f(6)} -> {f(7)}/{f(8)}")
    print(f"mislabel-detection loss-AUC: {f(9)} -> {f(10)}")
    print(f"early filter: keep {int(a[:,11].mean()+a[:,12].mean())} dropped; of 400 noise dropped {a[:,11].mean():.1f}, clean {a[:,12].mean():.1f} -> retrain test {f(13)}")
    print(f"late  filter: of 400 noise dropped {a[:,14].mean():.1f}, clean {a[:,15].mean():.1f} -> retrain test {f(16)}")


if __name__ == "__main__":
    main()
