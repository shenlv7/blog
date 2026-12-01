#!/usr/bin/env python3
"""早退在 batch 里到底省不省时间：带宽受限的 decode 成本模型（离散事件模拟，非 GPU 实测）

模型：7B / 32 层 / fp16，A100-80G（HBM 2039 GB/s，fp16 dense 312 TFLOPS）。
每层成本 = max(读权重, 活跃 token 的算力) + 固定 kernel 开销。
结论来自模型算出来的数，不是实测；盲区写在文末。
"""
import numpy as np

P_TOTAL = 7.0e9          # 参数量
L = 32                   # 层数
BW = 2039e9              # A100 80GB HBM 带宽 B/s
PEAK = 312e12            # A100 fp16 dense FLOPS
OVH = 5e-6               # 每层 kernel 启动/规约固定开销（秒）
GATE = 4e-6              # 逐 token 早退要多一次门控与 gather/scatter（秒/层）

params_layer = P_TOTAL / L
bytes_layer = params_layer * 2          # fp16
t_weight = bytes_layer / BW             # 读一遍该层权重的墙钟时间
t_flop = 2 * params_layer / PEAK        # 单个 token 过该层的算力时间
ridge = t_weight / t_flop               # 算术强度转折点（batch 多大才变算力瓶颈）

# 置信度策略给出的退出层分布：10% 在 8 层、25% 在 16 层、40% 在 24 层、25% 跑满
DEPTHS = np.array([8, 16, 24, 32])
PROBS = np.array([0.10, 0.25, 0.40, 0.25])
rng = np.random.default_rng(7)
STEPS, N = 200, 32
d = rng.choice(DEPTHS, size=(STEPS, N), p=PROBS)   # 每个 batch 每个序列的退出层

print(f"每层权重 {bytes_layer/1e6:.0f} MB，读一次 {t_weight*1e3:.3f} ms；"
      f"单 token 算力 {t_flop*1e6:.2f} us；带宽/算力转折 batch = {ridge:.0f}")
print(f"满载一层: {L} 层 = {L*(t_weight+OVH)*1e3:.2f} ms/step\n")

# 1) 满载：所有 token 跑满 32 层
t_full = L * (t_weight + OVH)
flops_full = L

# 2) 逐 token 早退，但 batch 仍逐层稠密执行
t_token = 0.0
layers_with_work = 0
for l in range(L):
    active = (d > l).sum(axis=1)                 # 每个 step 该层还有几个 token
    layers_with_work += (active > 0).mean()
    t_token += np.where(active > 0, np.maximum(t_weight, active * t_flop) + OVH + GATE, 0).mean()
flops_token = np.minimum(d, L).mean()
flops_ratio = flops_token / L

# 3) batch=1：整个 batch 只有一个序列，退出即跳过整层
t_single = (d[:, 0] * (t_weight + OVH)).mean()
t_single_p50 = np.percentile(d[:, 0], 50) * (t_weight + OVH)

# 4) 按退出层分组、每组单独跑（排序批处理）
group_time = 0.0
for step in d:
    for g in DEPTHS:
        if (step == g).any():
            group_time += g * (t_weight + OVH)
t_group = group_time / STEPS

print("模式                         FLOPs 占比   墙钟(ms/step)   相对满载")
for name, fl, t in [
    ("满载 32 层", 1.0, t_full),
    ("逐 token 早退 @ batch32", flops_ratio, t_token),
    ("早退 @ batch=1（均值）", flops_ratio, t_single),
    ("按退出层分 4 组串行", flops_ratio, t_group),
]:
    print(f"{name:26s} {fl*100:8.1f}%   {t*1e3:10.3f}      {t/t_full:7.2f}x")
print(f"batch=1 中位退出层 {np.percentile(d[:,0],50):.0f} 层，"
      f"中位延迟 {t_single_p50*1e3:.2f} ms\n")

# 5) 自投机解码：前 E 层出草稿，满载验证 k 个 token
E, k = 8, 4
cost_units = (E + L) / L            # 理想模型：验证一次 = 一次满载前向（仍读一遍权重）
print(f"自投机：草稿 {E} 层 + 验证 {L} 层，k={k}")
print("token 接受率  每次验证净得 token  相对自回归加速")
for a in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
    # 验证按前缀接受，最多 k 个，验证器再多给 1 个
    got = sum(a ** i for i in range(k + 1))
    print(f"{a*100:9.0f}%   {got:18.2f}   {got/cost_units:10.2f}x")


def speedup(a, k=k, cost=cost_units):
    return sum(a ** i for i in range(k + 1)) / cost


lo, hi = 0.01, 0.99
for _ in range(60):
    mid = (lo + hi) / 2
    if speedup(mid) < 1.0:
        lo = mid
    else:
        hi = mid
print(f"\n盈亏平衡接受率：{hi*100:.1f}%（理想模型；真实系统另有草稿头/采样/KV 开销，阈值更高）")
print(f"实测锚点：LayerSkip 论文 Table A5，Llama-7B code，E=6 早退 170 tok/s，"
      f"ROUGE-2 0.0035；自投机 62 tok/s、45% 接受率、ROUGE-2 0.0513（AR 34 tok/s）")
