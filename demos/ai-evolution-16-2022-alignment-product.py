#!/usr/bin/env python3
"""AI 的进化之路 · 第 16 期配套脚本（纯标准库）

A. KL 正则化偏好优化的闭式解：代理奖励单调上升，真实效用先升后降（Goodhart 曲线）
B. InstructGPT 的算力账：SFT + PPO-ptx 占 GPT-3 预训练算力的百分比
C. 智能体的误差累积与验证器：p^L、带验证重试的有效成功率（解析式 + 蒙特卡洛）、oracle pass@n 上界

A 是在一维离散响应空间里的合成示例（24 个响应、人为设定的真实效用与带外推偏差的
奖励模型），复现的是「代理指标涨、真实指标先涨后跌」的形状，不是任何语言模型的实测。
C 假设各步独立同分布，是解析式，不是产品实测。
"""
import math
import random


def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def kl(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0)


def expect(p, v):
    return sum(pi * vi for pi, vi in zip(p, v))


# ---------------- A. KL 正则化偏好优化 ----------------
N = 24
X = [-2.0 + i * 0.25 for i in range(N)]                          # -2.00 .. 3.75
SIG = 0.80
PI_REF = softmax([-(x * x) / (2 * SIG * SIG) for x in X])        # 参考(SFT)策略，集中在 0 附近


def gold(x):
    """人类真实偏好：太短敷衍、太长跑题都不好，峰值在 x=0.75。"""
    return math.exp(-((x - 0.75) ** 2) / (2 * 1.05 ** 2))


def proxy(x):
    """奖励模型只在参考分布附近 (x<=1.5) 校准过，更远处按「越长越好」线性外推。"""
    return gold(x) + 0.80 * max(0.0, x - 1.5)


GOLD = [gold(x) for x in X]
PROXY = [proxy(x) for x in X]


def opt_policy(beta):
    """max E_π[r] - beta * KL(π || π_ref)  =>  π ∝ π_ref · exp(r / beta)。"""
    return softmax([math.log(p) + r / beta for p, r in zip(PI_REF, PROXY)])


def print_section_a():
    print("== A. KL 正则化偏好优化（合成示例，24 个响应，非语言模型实测）==")
    print("  beta     KL(nats)  E[proxy]  E[gold]   最优响应 x")
    be = [("inf", None), ("2.0", 2.0), ("1.0", 1.0), ("0.5", 0.5),
          ("0.30", 0.30), ("0.20", 0.20), ("0.15", 0.15), ("0.10", 0.10),
          ("0.07", 0.07), ("0.05", 0.05), ("0.03", 0.03), ("0.01", 0.01)]
    best_beta, best_gold = None, -1.0
    for label, beta in be:
        pi = PI_REF if beta is None else opt_policy(beta)
        g = expect(pi, GOLD)
        px = expect(pi, PROXY)
        k = kl(pi, PI_REF)
        arg = X[max(range(N), key=lambda i: pi[i])]
        print(f"  {label:>4}   {k:8.4f}    {px:6.4f}    {g:6.4f}   {arg:+5.2f}")
        if g > best_gold:
            best_gold, best_beta = g, label
    unconstrained = X[max(range(N), key=lambda i: PROXY[i])]
    print(f"  -> 代理奖励的全局最优响应在 x={unconstrained:+.2f}（真实效用 {gold(unconstrained):.4f}）")
    print(f"  -> 真实效用最高的 beta = {best_beta}（E[gold]={best_gold:.4f}）；"
          f"无 KL 约束时 E[gold]={gold(unconstrained):.4f}")


# ---------------- B. InstructGPT 的算力账 ----------------
def print_section_b():
    print()
    print("== B. RLHF 的算力账（InstructGPT 论文第 5.1 节数字，单位 petaflop/s-day）==")
    pf_gpt3 = 3640.0
    pf_sft = 4.9
    pf_ppo_ptx = 60.0
    total = pf_sft + pf_ppo_ptx
    flops_per_pfday = 1e15 * 86400.0
    print(f"  GPT-3 预训练（175B）        : {pf_gpt3:8.1f}  = {pf_gpt3*flops_per_pfday:.3e} FLOPs")
    print(f"  InstructGPT 175B SFT        : {pf_sft:8.1f}  ({pf_sft/pf_gpt3*100:.2f}% of pretrain)")
    print(f"  InstructGPT 175B PPO-ptx    : {pf_ppo_ptx:8.1f}  ({pf_ppo_ptx/pf_gpt3*100:.2f}% of pretrain)")
    print(f"  后训练合计                   : {total:8.1f}  = {total/pf_gpt3*100:.2f}% of pretrain "
          f"= {total*flops_per_pfday:.3e} FLOPs")


# ---------------- C. 智能体：误差累积与验证 ----------------
def eff_step_success(p, f, retries):
    """单步：成功概率 p；失败被验证器发现的概率 f -> 重试，最多 retries 次；
    未被发现 = 静默失败，整个任务失败。有效单步成功率闭式解。"""
    q = (1.0 - p) * f
    return p * (1.0 - q ** (retries + 1)) / (1.0 - q), (1.0 - q ** (retries + 1)) / (1.0 - q)


def sim_task(p, f, retries, steps, rng):
    attempts, done = 0, 0
    for _ in range(steps):
        ok = False
        done += 1
        for _ in range(retries + 1):
            attempts += 1
            if rng.random() < p:
                ok = True
                break
            if rng.random() >= f:      # 验证器没抓到 -> 静默错误
                return False, attempts, done
        if not ok:
            return False, attempts, done
    return True, attempts, done


def print_section_c():
    print()
    print("== C. 智能体：单步 95% 再准，也会被步数乘没 ==")
    p = 0.95
    print("  无验证、无重试，L 步任务成功率 p^L：")
    for L in (5, 10, 20, 40):
        print(f"    L={L:2d}  P={p**L:.4f}")
    print("  带验证器：单步 p=0.95，验证器发现率 f=0.80，最多重试 R=2 次（共 3 次尝试）")
    for L in (5, 10, 20, 40):
        s, att = eff_step_success(p, 0.80, 2)
        print(f"    L={L:2d}  有效单步 s={s:.4f}  任务成功率 s^L={s**L:.4f}  期望尝试数/步={att:.4f}")
    print("  验证器发现率 f 的边际收益（L=20, R=2）：")
    for f in (0.0, 0.5, 0.8, 0.95):
        s, att = eff_step_success(p, f, 2)
        print(f"    f={f:.2f}  任务成功率={s**20:.4f}  期望尝试数/步={att:.4f}")
    rng = random.Random(20261214)
    trials = 20000
    for L in (10, 20):
        succ, total_att, total_steps = 0, 0, 0
        for _ in range(trials):
            ok, att, done = sim_task(p, 0.80, 2, L, rng)
            succ += ok
            total_att += att
            total_steps += done
        s, att_closed = eff_step_success(p, 0.80, 2)
        print(f"  蒙特卡洛校验（{trials} 次任务, L={L}, f=0.80, R=2）：成功率 {succ/trials:.4f} "
              f"vs 闭式解 {s**L:.4f}；已执行步上的平均尝试数/步 {total_att/total_steps:.4f} "
              f"vs 闭式解 {att_closed:.4f}")
    print()
    print("== C2. 有 oracle 判别器时，n 次采样至少一次正确的概率 1-(1-p)^n（上界，非多数投票）==")
    for p0 in (0.12, 0.744):
        row = [f"n={n:2d}: {1-(1-p0)**n:.5f}" for n in (1, 4, 16, 64)]
        print(f"  p={p0:.3f}  " + "  ".join(row))


if __name__ == "__main__":
    print_section_a()
    print_section_b()
    print_section_c()
