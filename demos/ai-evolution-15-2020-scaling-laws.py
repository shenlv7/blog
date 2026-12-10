#!/usr/bin/env python3
"""
AI 的进化之路 · 第 15 期 (2020) —— 规模本身变成可预测的方法

复算 Kaplan et al. 2020 (arXiv:2001.08361) 的两件事：
  1. 联合损失面  L(N,D) = [(Nc/N)^(aN/aD) + Dc/D]^aD
  2. 固定算力下的最优分配：C ~= 6*N*D，把 N 扫一遍找 L 的最小值
常数取自论文 1.2 节（WebText2 上的拟合值，N 为非嵌入参数）。
纯标准库，无 numpy。
"""
import math

# ---- 论文 1.2 节的拟合常数 ----------------------------------------------
NC, AN = 8.8e13, 0.076          # L(N) = (Nc/N)^aN
DC, AD = 5.4e13, 0.095          # L(D) = (Dc/D)^aD
FLOP_PER_TOKEN = 6.0            # C ~= 6*N 每 token（前向 2N + 反向约 4N）


def loss(N, D):
    """Kaplan et al. 式 (1.5)：参数不足与数据不足两种瓶颈的合成。"""
    return ((NC / N) ** (AN / AD) + DC / D) ** AD


def grid_optimum(C, lo=8, hi=14, n=6001):
    """在固定算力 C 下扫描 log10(N)，取 L 最小的 (N, D)。"""
    best = None
    for i in range(n):
        N = 10 ** (lo + (hi - lo) * i / (n - 1))
        D = C / (FLOP_PER_TOKEN * N)
        L = loss(N, D)
        if best is None or L < best[2]:
            best = (N, D, L)
    return best


def fit_slope(xs, ys):
    """对 log10-log10 数据做最小二乘，返回斜率。"""
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


print("== 1. 单一瓶颈检查：参数翻倍，loss 乘 2^-0.076 = %.4f ==" % 2 ** -AN)
for N in (1e9, 1e10, 1e11):
    D = 1e12   # 数据足够大，把 D 项压到很小，只看 N 项
    print(f"  N={N:9.0e}  L={loss(N, D):.4f}  L(2N)/L(N)={loss(2 * N, D) / loss(N, D):.4f}")

print("\n== 2. 固定算力下的最优 (N, D)：C ≈ 6ND ==")
budgets = [1e20, 1e21, 1e22, 1e23, 3.14e23, 1e24, 1e25]
rows = []
for C in budgets:
    N, D, L = grid_optimum(C)
    rows.append((C, N, D, L))
    print(f"  C={C:8.2e}  N*={N:8.3e}  D*={D:8.3e}  tokens/param={D / N:7.1f}  L*={L:.4f}")

xs = [math.log10(r[0]) for r in rows]
print("  拟合指数：N* ∝ C^%.3f ，D* ∝ C^%.3f"
      % (fit_slope(xs, [math.log10(r[1]) for r in rows]),
         fit_slope(xs, [math.log10(r[2]) for r in rows])))

print("\n== 3. GPT-3 的账（论文 2005.14165：175B 参数 / 300B token）==")
C3 = FLOP_PER_TOKEN * 175e9 * 300e9
L3 = loss(175e9, 300e9)
N_opt, D_opt, L_opt = grid_optimum(C3)
print(f"  训练算力 C = 6*175e9*300e9 = {C3:.2e} FLOPs")
print(f"  GPT-3 实际      N=1.75e11  D=3.00e11  tokens/param={3e11 / 1.75e11:.1f}  L={L3:.4f}")
print(f"  同一预算最优点  N={N_opt:.2e}  D={D_opt:.2e}  tokens/param={D_opt / N_opt:.1f}  L={L_opt:.4f}")
print(f"  按此曲面，同一算力下把参数换小、数据换多，loss 低 {L3 - L_opt:.4f} nats，"
      f"困惑度比 exp(-ΔL) = {math.exp(-(L3 - L_opt)):.3f}")

print("\n== 4. 2022 年 Chinchilla 的另一条分配规则：D = 20N ==")
for C in (3.14e23, 5.76e23):
    N = math.sqrt(C / (20 * FLOP_PER_TOKEN))
    D = 20 * N
    print(f"  C={C:.2e}  ->  N={N:.2e}  D={D:.2e}  tokens/param=20")
print("  （Chinchilla 原文：70B 参数 / 1.4T token，与 Gopher 同算力，MMLU 67.5%）")

print("\n== 5. 数据墙：同一模型，数据不跟着加，参数就白加 ==")
N = 1e11
for ratio in (1, 5, 20, 100, 1000):
    print(f"  tokens/param={ratio:6d}  L={loss(N, ratio * N):.4f}")
