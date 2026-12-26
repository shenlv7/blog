#!/usr/bin/env python3
"""123 | KL 的两个方向：同一个双峰老师、同一个学生族 N(m, s^2)，
KL(p||q) 把学生摊成两峰之间的宽高斯（s=3.166），KL(q||p) 只肯学一个峰（m=-3.0, s=1.02）。

纯 numpy，无任何模型调用。五段：
  1. 闭式 vs 数值：两个 KL 方向给 N(m, s^2) 学生的解
  2. 诊断：同一个学生的两个 KL 值不对称 / 峰密度比 / 样本覆盖率 / 逐峰 NLL
  3. 权重扫描 w ∈ [0.5, 0.98]：平均 NLL 上均值寻峰几乎永远赢，交叉点为 99.85/0.15
  4. RLHF 落地面：k1 / k2 / k3 三个 KL 估计器（Schulman 2020）的偏差与方差
  5. 学生换成两个高斯：正向 EM 0.2 就能逃出对称解，反向梯度要到 0.6
"""
import numpy as np
from math import erf

LOG2PI = np.log(2.0 * np.pi)
A, B = -3.0, 3.0                        # 老师两个峰的中心
X = np.linspace(-30.0, 30.0, 60001)     # 细网格：算终值
DX = X[1] - X[0]
XO = np.linspace(-30.0, 30.0, 4001)     # 粗网格：做搜索
DXO = XO[1] - XO[0]
XK = np.linspace(-30.0, 30.0, 2001)     # 第 5 段用
DXK = XK[1] - XK[0]


def log_norm(x, mu, sd):
    return -0.5 * LOG2PI - np.log(sd) - 0.5 * ((x - mu) / sd) ** 2


def log_teacher(x, w):
    return np.logaddexp(np.log(w) + log_norm(x, A, 1.0),
                        np.log(1.0 - w) + log_norm(x, B, 1.0))


# ---------------- KL 网格评估（向量化） -------------------------------------
def kl_grid(ms, ss, logp, x=XO, dx=DXO):
    ms = np.asarray(ms, float)[:, None, None]
    ss = np.asarray(ss, float)[None, :, None]
    xg = x[None, None, :]
    LQ = -0.5 * LOG2PI - np.log(ss) - 0.5 * ((xg - ms) / ss) ** 2
    P = np.exp(logp)[None, None, :]
    Q = np.exp(np.clip(LQ, -700, 700))
    fwd = np.sum(P * (logp[None, None, :] - LQ), axis=2) * dx
    rev = np.sum(Q * (LQ - logp[None, None, :]), axis=2) * dx
    return fwd, rev


def best_2d(kind, w, logp_o, m_lo=-8.0, m_hi=8.0, s_lo=0.2, s_hi=9.0, n=81, passes=4):
    bm, bs, bv = 0.0, 1.0, np.inf
    for _ in range(passes):
        ms = np.linspace(m_lo, m_hi, n)
        ss = np.exp(np.linspace(np.log(s_lo), np.log(s_hi), n // 3 + 1))
        fwd, rev = kl_grid(ms, ss, logp_o)
        M = fwd if kind == "fwd" else rev
        i, j = np.unravel_index(np.argmin(M), M.shape)
        bm, bs, bv = float(ms[i]), float(ss[j]), float(M[i, j])
        m_span = (m_hi - m_lo) / (n - 1) * 5
        l_span = (np.log(s_hi) - np.log(s_lo)) / (n // 3) * 5
        m_lo, m_hi = bm - m_span, bm + m_span
        s_lo, s_hi = max(bs * np.exp(-l_span), 1e-3), min(bs * np.exp(l_span), 50.0)
    return bm, bs, bv


def kl_fwd(m, s, w, logp):
    lq = log_norm(X, m, s)
    mk = logp > -700
    return float(np.sum(np.exp(logp[mk]) * (logp[mk] - lq[mk])) * DX)


def kl_rev(m, s, w, logp):
    lq = log_norm(X, m, s)
    mk = lq > -700
    return float(np.sum(np.exp(lq[mk]) * (lq[mk] - logp[mk])) * DX)


def nll_gauss(m, s, w):
    """E_p[-log q] 闭式：0.5 log(2pi s^2) + (var_p + (mu_p - m)^2)/(2 s^2)"""
    mu_p = w * A + (1 - w) * B
    var_p = 1.0 + 36.0 * w * (1 - w)
    return 0.5 * np.log(2 * np.pi * s * s) + (var_p + (mu_p - m) ** 2) / (2 * s * s)


def nll_mode(m, s, center):
    """只看来自某一个峰的样本：E_{N(center,1)}[-log q]"""
    return 0.5 * np.log(2 * np.pi * s * s) + (1.0 + (center - m) ** 2) / (2 * s * s)


def peak_ratio(m, s, w, center):
    q = np.exp(log_norm(np.array([center]), m, s))[0]
    p = np.exp(log_teacher(np.array([center]), w)[0])
    return float(q / p)


def near_mode_frac(m, s, radius=1.0):
    f = lambda t: 0.5 * (1.0 + erf((t - m) / (s * np.sqrt(2.0))))
    return float((f(A + radius) - f(A - radius)) + (f(B + radius) - f(B - radius)))


def sec(tag):
    print("\n" + "=" * 74)
    print(tag)
    print("=" * 74)


# ---------------------------------------------------------------- 1. 两个方向的解
sec("1) w=0.5 的双峰老师：KL(p||q) 与 KL(q||p) 各给出什么学生")
w = 0.5
logp, logp_o = log_teacher(X, w), log_teacher(XO, w)
m_f, s_f, v_f = best_2d("fwd", 0.5, logp_o)
m_r, s_r, v_r = best_2d("rev", 0.5, logp_o)
m_cf, s_cf = w * A + (1 - w) * B, np.sqrt(1.0 + 36.0 * w * (1 - w))
print(f"KL(p||q) 数值最优 : m={m_f:+.4f}  s={s_f:.4f}  value={v_f:.6f}")
print(f"KL(p||q) 闭式最优 : m={m_cf:+.4f}  s={s_cf:.4f}  value={kl_fwd(m_cf, s_cf, w, logp):.6f}")
print(f"KL(q||p) 数值最优 : m={m_r:+.4f}  s={s_r:.4f}  value={v_r:.6f}")
print("\n同一个学生的两个 KL 值（不对称）:")
for tag, (m, s) in [("正向解", (m_f, s_f)), ("反向解", (m_r, s_r))]:
    print(f"  {tag} m={m:+.3f} s={s:.3f}: KL(p||q)={kl_fwd(m, s, w, logp):9.4f}"
          f"   KL(q||p)={kl_rev(m, s, w, logp):9.4f}")
print("\n反向 KL 沿 m 的切片（s=1.0）：m=0 是驻点，看它是极小还是极大")
for m in (-2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0):
    print(f"  m={m:+5.1f}  KL(q||p)={kl_rev(m, 1.0, w, logp):9.4f}")
h = 0.05
print("  m=0 处二阶差分:",
      f"{(kl_rev(h, 1.0, w, logp) - 2 * kl_rev(0.0, 1.0, w, logp) + kl_rev(-h, 1.0, w, logp)) / h ** 2:+.4f}")

# ---------------------------------------------------------------- 2. 诊断
sec("2) 两个解的诊断：峰密度比 / 样本覆盖率 / 逐峰 NLL")
for tag, (m, s) in [("正向 KL 解", (m_f, s_f)), ("反向 KL 解", (m_r, s_r))]:
    print(f"{tag}: m={m:+.3f} s={s:.3f}")
    print(f"  q(峰A)/p(峰A)={peak_ratio(m, s, w, A):.4g}   q(峰B)/p(峰B)={peak_ratio(m, s, w, B):.4g}")
    print(f"  学生样本落在 |x-峰|<1 的比例: {near_mode_frac(m, s):.4f}")
    print(f"  老师样本上平均 NLL: {nll_gauss(m, s, w):.4f}"
          f" | 只看峰A的样本 {nll_mode(m, s, A):.4f} | 只看峰B的样本 {nll_mode(m, s, B):.4f}")

# ---------------------------------------------------------------- 3. 权重扫描
sec("3) 老师两峰权重 w 扫描：均值寻峰 vs 寻峰塌缩（老师样本上的平均 NLL, nats）")
print(f"{'w':>6} {'正向m':>8} {'正向s':>7} {'NLL_fwd':>8} {'反向m':>8} {'反向s':>7} {'NLL_rev':>8} {'谁赢':>5}")
for w in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98):
    logp_o = log_teacher(XO, w)
    mf, sf, _ = best_2d("fwd", w, logp_o, n=81, passes=4)
    mr, sr, _ = best_2d("rev", w, logp_o, n=81, passes=4)
    nf, nr = nll_gauss(mf, sf, w), nll_gauss(mr, sr, w)
    print(f"{w:6.2f} {mf:+8.3f} {sf:7.3f} {nf:8.3f} {mr:+8.3f} {sr:7.3f} {nr:8.3f}"
          f" {'正向' if nf < nr else '反向':>5}")
print("\n交叉点（闭式）：正向 NLL=0.5log(2pi s_p^2)+0.5；反向 NLL=w*(0.5log2pi+0.5)+(1-w)*(0.5log2pi+18)")
nll_f = lambda w: 0.5 * np.log(2 * np.pi * (1 + 36 * w * (1 - w))) + 0.5
nll_r = lambda w: w * (0.5 * LOG2PI + 0.5) + (1 - w) * (0.5 * LOG2PI + 18.0)
ws = np.linspace(0.5, 0.9999, 400001)
d = nll_f(ws) - nll_r(ws)
for i in np.where(np.diff(np.sign(d)))[0]:
    print(f"  交叉 w≈{ws[i]:.4f}: 正向 {nll_f(ws[i]):.4f} vs 反向 {nll_r(ws[i]):.4f}")

# ---------------------------------------------------------------- 4. KL 估计器
sec("4) RLHF 落地面：k1 / k2 / k3（Schulman 2020）三个估计器，x~pi，r=pi_ref/pi")
rng = np.random.default_rng(11)
print(f"{'pi':>14} {'真值KL':>8} | {'k1 均值':>9} {'k1 std':>8} | {'k2 均值':>9} {'k2 std':>8} | "
      f"{'k3 均值':>9} {'k3 std':>8}")
for mu, sd in [(0.0, 3.166), (0.0, 1.0), (0.0, 6.0)]:
    n, rep = 20000, 300
    xs = rng.normal(mu, sd, (rep, n))
    lr = log_teacher(xs, 0.5) - log_norm(xs, mu, sd)      # log r, r = pi_ref / pi
    r = np.exp(lr)
    k1 = -lr.mean(1)
    k2 = (0.5 * lr ** 2).mean(1)
    k3 = ((r - 1.0) - lr).mean(1)
    true_kl = kl_rev(mu, sd, 0.5, logp)                    # 细网格积分，独立于样本
    print(f"{f'N(0,{sd})':>14} {true_kl:8.4f} | {k1.mean():9.4f} {k1.std():8.4f} | "
          f"{k2.mean():9.4f} {k2.std():8.4f} | {k3.mean():9.4f} {k3.std():8.4f}")
print("  真值由细网格积分给出；每组 300 批 × 20000 条样本")

# ---------------------------------------------------------------- 5. 两个高斯的学生
sec("5) 学生换成 2 个高斯：正向 EM vs 反向梯度（w=0.5）")
p_grid = np.exp(log_teacher(XK, 0.5)) * DXK


def lgk(x, m, s):
    return -0.5 * LOG2PI - np.log(s) - 0.5 * ((x - m) / s) ** 2


def em2(ms, ss, ws, iters=300):
    ms, ss, ws = np.array(ms, float), np.array(ss, float), np.array(ws, float)
    for _ in range(iters):
        L = np.log(ws)[:, None] + lgk(XK[None, :], ms[:, None], ss[:, None])
        tot = np.logaddexp(L[0], L[1])
        r = np.exp(L - tot[None, :])
        wgt = r * p_grid[None, :]
        z = wgt.sum(1)
        ws = z / p_grid.sum()
        ms = (wgt * XK[None, :]).sum(1) / z
        ss = np.sqrt((wgt * (XK[None, :] - ms[:, None]) ** 2).sum(1) / z)
    lq = np.logaddexp(np.log(ws[0]) + lgk(XK, ms[0], ss[0]),
                      np.log(ws[1]) + lgk(XK, ms[1], ss[1]))
    kl = float(np.sum(p_grid * (log_teacher(XK, 0.5) - lq)))
    return ms, ss, ws, kl


for name, (ms0, ss0) in [("EM init m=(±0.2) s=2", ((-0.2, 0.2), (2.0, 2.0))),
                         ("EM init m=(±0.05) s=3", ((-0.05, 0.05), (3.0, 3.0)))]:
    ms, ss, ws, kl = em2(ms0, ss0, [0.5, 0.5])
    print(f"{name:24s} -> m=({ms[0]:+.3f},{ms[1]:+.3f}) s=({ss[0]:.3f},{ss[1]:.3f}) "
          f"w=({ws[0]:.3f},{ws[1]:.3f}) KL={kl:.4f}")


def logq2(par):
    w1 = 1.0 / (1.0 + np.exp(-par[4]))
    return np.logaddexp(np.log(w1) + lgk(XK, par[0], np.exp(par[2])),
                        np.log(1 - w1) + lgk(XK, par[1], np.exp(par[3])))


def obj2(par):
    lq = logq2(par)
    return float(np.sum(np.exp(lq) * (lq - log_teacher(XK, 0.5))) * DXK)


def grad2(par, eps=1e-3):
    g = np.zeros_like(par)
    for i in range(len(par)):
        e = np.zeros_like(par)
        e[i] = eps
        g[i] = (obj2(par + e) - obj2(par - e)) / (2 * eps)
    return g


for sep in (0.02, 0.3, 0.6):
    par = np.array([-sep, sep, 0.0, 0.0, 0.0])
    for _ in range(2500):
        par = par - 0.02 * grad2(par)
    w1 = 1.0 / (1.0 + np.exp(-par[4]))
    print(f"GD init m=(±{sep}) s=1 -> m=({par[0]:+.3f},{par[1]:+.3f}) "
          f"s=({np.exp(par[2]):.3f},{np.exp(par[3]):.3f}) w=({w1:.3f},{1-w1:.3f}) KL={obj2(par):.4f}")
