#!/usr/bin/env python3
"""127 | RLVR 的 pass@1 涨、pass@k 跌：一个纯 numpy 的玩具策略梯度实验。

模型（不是 LLM 实测，是离散策略模拟）：
  - S=48 个「推理策略」（把 chain-of-thought 的解法风格压成一个离散变量）
  - P=400 道题：75% 是「通用题」，由 8 个通用策略里随机 3~8 个解得出；
                25% 是「窄题」，由 40 个专精策略里随机 1~2 个解得出（每道题不一样）
  - 参数共享抽象成一张共享 logits：所有题共用同一份 48 维策略偏好
  - RLVR = GRPO 式分组相对优势 + 策略梯度；对照组 = 加 KL 拉回 base 的先验
  - 度量：pass@k 用无偏闭式 1 - (1-q)^k（q 为该题所有合法策略的总概率质量）
"""
import numpy as np

P, S, NG = 400, 48, 8
rng = np.random.default_rng(20261230)


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


# ---------- 1. 造题：解矩阵 valid[p, s] ----------
is_easy = rng.random(P) < 0.75
valid = np.zeros((P, S), dtype=bool)
for p in range(P):
    if is_easy[p]:                      # 通用题：3~8 个通用策略能解
        valid[p, rng.choice(NG, rng.integers(3, 9), replace=False)] = True
    else:                               # 窄题：1~2 个专精策略能解，每题不同
        valid[p, NG + rng.choice(S - NG, rng.integers(1, 3), replace=False)] = True

perm = rng.permutation(P)
tr, te = perm[:300], perm[300:]
valid_tr, valid_te = valid[tr], valid[te]
easy_te = is_easy[te]

# ---------- 2. base 策略分布（非均匀，模拟 pretrain 的先验）----------
base_logits = rng.normal(0.0, 0.6, S)


def entropy(pi):
    return float(-(pi * np.log(pi + 1e-300)).sum())


def metrics(logits, T=1.0):
    pi = softmax(logits, T)
    q = valid_te @ pi                              # 每题的正确概率质量
    pm = lambda k: 1 - (1 - q) ** k                # pass@k（有放回闭式）
    unsolv = float((q < 1e-3)[~easy_te].mean())     # 窄题里「几乎抽不到」的比例
    return dict(p1=float(q.mean()), p16=float(pm(16).mean()), p64=float(pm(64).mean()),
                p256=float(pm(256).mean()),
                p1e=float(q[easy_te].mean()), p1h=float(q[~easy_te].mean()),
                p64h=float(pm(64)[~easy_te].mean()), p64e=float(pm(64)[easy_te].mean()),
                H=entropy(pi), dead=unsolv)


# ---------- 3. GRPO 式更新 ----------
def train(steps=400, lr=0.6, G=4, beta=0.0, seed=0):
    r = np.random.default_rng(seed)
    logits = base_logits.copy()
    hist = [dict(step=0, **metrics(logits))]
    curve = [(hist[0]['H'], hist[0]['p1'])]
    for step in range(1, steps + 1):
        pi = softmax(logits)
        idx = r.integers(0, len(tr), G * 60)        # 每步抽 240 个样本
        s = r.choice(S, size=len(idx), p=pi)
        rew = valid_tr[idx, s].astype(float)
        gid = np.repeat(np.arange(60), G)
        m = np.bincount(gid, rew) / G
        sd = np.sqrt(np.bincount(gid, rew * rew) / G - m ** 2 + 1e-12)
        adv = (rew - m[gid]) / (sd[gid] + 1e-8)     # 组内标准化
        # ∇log π(s) = e_s - π
        grad = np.zeros(S)
        np.add.at(grad, s, adv)
        grad -= adv.sum() * pi
        logits = logits + lr * grad / len(idx)
        if beta > 0:                                # KL 拉回 base 的先验
            logits = logits - lr * beta * (logits - base_logits) * 8
        if step in (50, 100, 200, 400):
            hist.append(dict(step=step, **metrics(logits)))
        if step % 20 == 0:
            d = metrics(logits)
            curve.append((d['H'], d['p1']))
    return logits, hist, curve


ll_van, h_van, c_van = train(beta=0.0, seed=1)
print('=== 每步指标（%），题集 100 道，pass@k 为有放回闭式 ===')
print(f'{"step":>5} {"pass@1":>7} {"pass@16":>8} {"pass@64":>8} {"pass@256":>9}'
      f' {"p@1易":>7} {"p@1难":>7} {"p@64难":>7} {"H":>6} {"窄题死区":>8}')
for d in h_van:
    print(f'{d["step"]:>5} {d["p1"]*100:>7.2f} {d["p16"]*100:>8.2f} {d["p64"]*100:>8.2f}'
          f' {d["p256"]*100:>9.2f} {d["p1e"]*100:>7.2f} {d["p1h"]*100:>7.2f}'
          f' {d["p64h"]*100:>7.2f} {d["H"]:>6.3f} {d["dead"]*100:>8.1f}')

# 三个种子的稳定性
print('\n种子稳健性（末态）：')
for sd in (1, 2, 3):
    ll, _, _ = train(beta=0.0, seed=sd)
    d = metrics(ll)
    print(f'  seed={sd}  pass@1={d["p1"]*100:.2f}  pass@64={d["p64"]*100:.2f}'
          f'  pass@64难={d["p64h"]*100:.2f}  H={d["H"]:.3f}')

# 熵干预：KL 拉回 base 的权衡曲线
print('\nKL 拉回 base（惩罚系数越大，熵留得越多）：')
print(f'{"beta":>6} {"pass@1":>7} {"pass@64":>8} {"p@64难":>7} {"H":>6} {"窄题死区":>8}')
for beta in (0.002, 0.005, 0.01, 0.02, 0.05):
    ll, _, _ = train(beta=beta, seed=1)
    d = metrics(ll)
    print(f'{beta:>6.3f} {d["p1"]*100:>7.2f} {d["p64"]*100:>8.2f} {d["p64h"]*100:>7.2f}'
          f' {d["H"]:>6.3f} {d["dead"]*100:>8.1f}')

base = h_van[0]
fin = h_van[-1]
print(f'\nbase -> RLVR 末态：pass@1 {base["p1"]*100:.2f} -> {fin["p1"]*100:.2f}；'
      f'pass@64 {base["p64"]*100:.2f} -> {fin["p64"]*100:.2f}；'
      f'pass@256 {base["p256"]*100:.2f} -> {fin["p256"]*100:.2f}')
print(f'窄题 pass@64：{base["p64h"]*100:.2f} -> {fin["p64h"]*100:.2f}，'
      f'死区 {base["dead"]*100:.1f}% -> {fin["dead"]*100:.1f}%')
print(f'Δ_SE = base pass@256 - RL pass@1 = {(base["p256"]-fin["p1"])*100:.1f} 个点'
      f'（论文六种 RL 算法实测 42.6~43.9）')

# 覆盖集：RL 试过多少种「解题策略」的支撑
pi_v, pi_b = softmax(ll_van), softmax(base_logits)
print(f'熵 H：base {entropy(pi_b):.3f} -> RLVR {entropy(pi_v):.4f}；'
      f'π 支撑(>1e-6) {int((pi_b>1e-6).sum())} -> {int((pi_v>1e-6).sum())} 个策略，'
      f'前 2 个策略质量 {np.sort(pi_v)[-2:].sum()*100:.3f}%')
print(f'通用策略(前 {NG} 个)总质量：base {pi_b[:NG].sum()*100:.1f}% -> RLVR {pi_v[:NG].sum()*100:.3f}%；'
      f'专精策略总质量 {pi_b[NG:].sum()*100:.1f}% -> {pi_v[NG:].sum()*100:.3f}%')

# RL 采出的样本在 base 眼里有多常见（对应论文的困惑度分析）
r2 = np.random.default_rng(7)
s_rl = r2.choice(S, 4000, p=pi_v)
lp_base = np.log(pi_b + 1e-300)
lp_rl = np.log(pi_v + 1e-300)
print(f'base 自身采样的平均 log π_base = {(pi_b*lp_base).sum():.3f}；'
      f'RL 采样的平均 log π_base = {lp_base[s_rl].mean():.3f}'
      f'（高出 {lp_base[s_rl].mean()-(pi_b*lp_base).sum():.3f} nats）')

# ---------- 4. R = -a·exp(H) + b 拟合（Cui et al. 2025 的经验律）----------
dense = c_van
Xs = np.array([[np.exp(h), 1.0] for h, _ in dense])
ys = np.array([r for _, r in dense])
coef, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
a, b = -coef[0], coef[1]
pred = Xs @ coef
r2fit = 1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
print(f'\n拟合 R = -a·exp(H) + b：a={a:.3f}, b={b:.3f}，R²={r2fit:.3f}；'
      f'预测上限 H=0 → R={-a+b:.3f}（实测末态 R={fin["p1"]:.3f}）')

# ---------- 5. 温度能救回 pass@64 吗 ----------
print('\n末态策略加温度（softmax(z/T)）：')
print(f'{"T":>5} {"pass@1":>7} {"pass@64":>8} {"p@1难":>7} {"p@64难":>7} {"H":>6}')
for T in (1.0, 1.5, 2.0, 3.0, 4.0):
    d = metrics(ll_van, T)
    print(f'{T:>5.1f} {d["p1"]*100:>7.2f} {d["p64"]*100:>8.2f} {d["p1h"]*100:>7.2f}'
          f' {d["p64h"]*100:>7.2f} {d["H"]:>6.3f}')
