---
title: "宽度 32→512：标准参数化下一步 Adam 就把 logits 挪了 12.5 倍，最优学习率跟着挪 10 倍；μP 把两步压到 1.7 / 3.3 倍"
description: "纯 numpy 两层 MLP（20 维两簇、20000 训练样本、5 种子，非 LLM 实测）：宽度从 32 加到 512，在 lr=1e-3 下走一步 Adam，测试集 logits 的 RMS 位移从 0.0251 涨到 0.3136（12.5 倍，宽度 16 倍，接近线性），最优学习率从 1e-2 掉到 1e-3（10 倍）。把输出层 lr 按 32/width 缩（μP）后，同一步的位移只从 0.0251 到 0.0417（1.66 倍），最优 lr 停在 1e-2~3e-3（3.3 倍）；拿宽度 32 调出的 lr=1e-2 直接跑宽度 256，SP 的测试 loss 是 0.4723（该宽度最优 0.4550），μP 是 0.4607（最优 0.4533）。"
pubDate: 2026-12-18
tags: ["AI核心概念", "μP", "宽度缩放", "超参数迁移", "Adam", "初始化", "MLP"]
difficulty: advanced
series: "ai-concepts"
seriesOrder: 116
slug: "ai-concepts-116-mup-width-lr-transfer"
---

> 同一个两层 MLP，宽度从 32 换成 512，初始化方差不变、优化器不变，只有隐藏层宽了 16 倍。
> 宽度 32 上最合适的学习率是 1e-2；到了宽度 512，最优值掉到 1e-3——差 10 倍。
> 差别在第 1 步就写好了：Adam 每一步给每个权重 ±lr，而 logits 是 width 个隐藏单元的加权和，宽度翻倍，迈出去的步子就翻倍。把输出层 lr 乘 32/width 抵消它（μP），一步位移从 12.5 倍压到 1.66 倍，最优 lr 的漂移从 10 倍压到 3.3 倍。

**读这篇要会**：矩阵乘的形状与 fan-in 概念 / 正态初始化方差按 1/fan_in 缩放 / Adam 的更新式（一阶动量除以二阶动量平方根）。

## 🎯 小模型扫出来的学习率，换个宽度就作废

做训练的人多多少少都试过：小宽度、小层数上把 lr 扫一遍，挑个最好的，再放大模型直接沿用。标准参数化（下称 SP）下这个做法有个已知的坑——**最优学习率本身是宽度的函数**。放大 16 倍宽度，从零重扫一遍 lr 的成本就跟着涨；到几百亿参数时，一次扫 6 个 lr 就是 6 次完整训练。

这篇用一个两层 MLP 把「漂移有多大」和「漂移从哪来」量出来。数据是 20 维里两团高斯（前 10 维各偏移 0.26，‖μ‖ = 0.26×√10 ≈ 0.82，贝叶斯上限 Φ(0.82) ≈ 79.4%），20000 条训练、2000 条测试。模型 `20 → width → 2`，隐藏层 ReLU，交叉熵，Adam（β=0.9/0.999，eps=1e-8），batch 128，跑 100 步，5 个种子平均。宽度取 32 / 64 / 128 / 256 / 512，lr 在 1e-4 ~ 3e-2 之间取 6 档。两种参数化：

- **SP**：所有层共用同一个 lr；隐藏层初始化 `N(0, 2/20)`，输出层 `N(0, 1/width)`。
- **μP**：初始化不变，只把输出层的 lr 改成 `lr × 32/width`（基准宽度 W0 = 32）；隐藏层与偏置仍用 lr。

这里只有输出层的 fan_in 等于宽度，所以只有它的 lr 需要随宽度缩；层数更深时，所有 fan_in 等于宽度的隐藏层都要按 1/width 缩 lr，那几条规则记在后面的表里。

## 🔬 漂移写在第一步里：一步位移 ∝ width

Adam 在第 1 步时，一阶矩和二阶矩的偏差校正把更新量简化成 `lr · sign(g)`——**每个权重的步长都是 lr，与梯度大小无关**。logits 是隐藏层的加权和，于是输出层那一步对 logits 的影响是：

```
Δlogit = Δh·W2 + h·ΔW2
Adam 第 1 步:  ΔW2 = −lr2 · sign(∂L/∂W2)     （逐元素 ±lr2）
‖h‖ = O(1)，width 个隐藏单元对同一组 logits 求和
  ⇒  ‖h·ΔW2‖  ∝  width · lr2
μP:  lr2 = lr · W0/width  ⇒  ‖h·ΔW2‖ 与宽度无关
```

所以不用等收敛，看 lr = 1e-3 走完第一步之后测试集 logits 的 RMS 变化就够了：

| 宽度 | SP 一步位移 | μP 一步位移 | SP / μP |
|---|---|---|---|
| 32 | 0.02510 | 0.02510 | 1.00 |
| 64 | 0.04539 | 0.02674 | 1.70 |
| 128 | 0.08466 | 0.02981 | 2.84 |
| 256 | 0.16123 | 0.03412 | 4.72 |
| 512 | 0.31363 | 0.04165 | 7.53 |

SP 每翻一倍宽度，第一步的位移涨 1.81 / 1.87 / 1.90 / 1.95 倍——非常接近严格的线性（2 倍），说明上面那条式子就是主项。μP 下只剩 1.07 / 1.11 / 1.14 / 1.22 倍：输出层的项被抵消了，残留增长来自隐藏层 W1 的更新（它的 fan_in 是输入维 20，不随宽度变，lr 按规则不缩）。

这一步位移翻倍，意味着 SP 下一旦 lr 固定，宽度越大、每一步走得越远；想让总更新幅度落在同样的可训练区间（不抖、不早停），lr 只能反着降。

## 🏗️ 规则只有三行，实测最优 lr 的漂移从 10 倍压到 3.3 倍

μP 的宽度缩放规则（Adam，按 Chen 等 2021 的 μP 与 Yang 等 2022 的 Hyperparameter Transfer）：

| 层 | 初始化方差 | SP 的 lr | μP 的 lr |
|---|---|---|---|
| 隐藏层（fan_in = 输入维 20） | 2 / fan_in | lr | lr（不缩） |
| 输出层（fan_in = width） | 1 / fan_in | lr | lr × W0/width |
| 偏置 b1 / b2 | 0 | lr | 同其所属层 |

100 步、5 种子平均，每个宽度各取测试 loss 最低的那档 lr：

| 宽度 | SP 最优 lr | SP test loss | μP 最优 lr | μP test loss |
|---|---|---|---|---|
| 32 | 1e-2 | 0.4526 | 1e-2 | 0.4526 |
| 64 | 1e-2 | 0.4544 | 1e-2 | 0.4518 |
| 128 | 3e-3 | 0.4551 | 1e-2 | 0.4533 |
| 256 | 1e-3 | 0.4550 | 3e-3 | 0.4533 |
| 512 | 1e-3 | 0.4588 | 3e-3 | 0.4580 |

SP 的最优 lr 从 1e-2 一路掉到 1e-3，漂了 10 倍——和一步位移那 12.5 倍是一个量级。μP 下停在 1e-2（32–128）和 3e-3（256–512）两档，漂 3.3 倍；宽度 256 上 1e-2 的 test loss 是 0.4607，比最优的 0.4533 差 0.0074，接近平坦。

把「宽度 32 上调出来的那股 lr」直接搬到更大宽度，是这条规则的实际用途：

| 搬法 | 宽度 256 的 test loss | 准确率 | 该宽度自己的最优 |
|---|---|---|---|
| SP，lr=1e-2（宽度 32 的最优） | 0.4723 | 77.53% | 0.4550 / 78.12% |
| μP，lr=1e-2（宽度 32 的最优） | 0.4607 | 78.16% | 0.4533 / 78.39% |
| μP，lr 乘 sqrt(32/width)（对照） | 0.4622 | 78.22% | 0.4527 / 78.28% |

用 1/width 缩的 μP 搬过去只差 0.0074 个 test loss，SP 差 0.0173；换成 1/√width 的中间档（0.4622）落在两者之间，说明指数不是随便挑的——需要 1/width 才把输出层那一项抵消干净。

## 💻 最小复现

下面这段只算「一步 Adam 后 logits 的位移」，8 次随机采样平均（随机样本代替两簇高斯数据，绝对值略低，SP 随宽度的斜率一致）。完整脚本（含 5 种子、lr 扫描、两种搬法对照、机制表）在 [demos/ai-concepts-116-mup-width-lr-transfer.py](https://github.com/shenlv7/blog/blob/main/demos/ai-concepts-116-mup-width-lr-transfer.py)。

```python
import numpy as np

D, H0, BS = 20, 32, 128

def step1(width, mode, seed, lr=1e-3):
    rng = np.random.default_rng(seed)
    Xb = rng.normal(size=(BS, D)).astype(np.float32)      # 随机一批样本
    yb = rng.integers(0, 2, BS)
    W1 = (rng.normal(size=(D, width)) * np.sqrt(2 / D)).astype(np.float32)
    W2 = (rng.normal(size=(width, 2)) * np.sqrt(1 / width)).astype(np.float32)
    b1 = np.zeros(width, np.float32); b2 = np.zeros(2, np.float32)
    lr2 = lr * (H0 / width) if mode == "mup" else lr       # μP 只改输出层的 lr
    h = Xb @ W1 + b1; r = np.maximum(h, 0); lg = r @ W2 + b2
    lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    p[np.arange(BS), yb] -= 1; p /= BS
    gW2 = r.T @ p; gb2 = p.sum(0); gh = p @ W2.T * (h > 0)
    gW1 = Xb.T @ gh; gb1 = gh.sum(0)
    L0 = r @ W2 + b2
    W1 -= lr * np.sign(gW1); b1 -= lr * np.sign(gb1)       # Adam 第 1 步: m/√v = sign(g)
    W2 -= lr2 * np.sign(gW2); b2 -= lr2 * np.sign(gb2)
    L1 = np.maximum(Xb @ W1 + b1, 0) @ W2 + b2
    return float(np.sqrt(((L1 - L0) ** 2).mean()))

for w in [32, 64, 128, 256, 512]:
    sp = np.mean([step1(w, "SP", s) for s in range(8)])
    mu = np.mean([step1(w, "mup", s) for s in range(8)])
    print(f"width={w:4d}  SP={sp:.5f}  mup={mu:.5f}")
```

```text
width=  32  SP=0.01919  mup=0.01919
width=  64  SP=0.03030  mup=0.01938
width= 128  SP=0.06000  mup=0.02378
width= 256  SP=0.12493  mup=0.03015
width= 512  SP=0.27918  mup=0.03937
```

## 💡 落到 LLM 上

- **宽度方向超参的迁移**：μP（Maximal Update Parametrization）写在 Yang & Hu 2020 的 Tensor Programs III 与 Chen 等 2021 的 Tensor Programs IV 里，Yang 等 2022 的 *Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer*（ICML 2022）把 40M 参数模型上调出的宽度方向超参用到 6.7B 的 GPT-3，报告说省掉了逐规模的超参搜索。能迁移的超参不只是 lr：初始化方差、注意力 logits 的 1/d_head 缩放、输出 head 的 1/width 系数都在这套规则里。
- **「每层的 lr 不是一个数」**：μP 要求按 fan_in 是宽度的那些层给不同 lr，所以开源训练栈里它通常以插件形式出现（Microsoft 的 `mup`：`set_base_shapes` 标出基准形状，optimizer wrapper 乘 1/width_mult）。不改层配置直接套 max(…)，这一条落不了地。
- **和 [76 篇](/blog/posts/ai-concepts-76-adam-first-step-warmup/)是同一个动作**：那边量到 lr=0.3 时 Adam 第 1 步就把参数搬走 44%，原因是第 1 步的更新量正是 lr·sign(g)、与梯度大小无关。这篇的机制表用的就是这一步的同一个性质，只不过把「每步搬多少权重」换成了「每步 logits 挪多远」，再乘上宽度。
- **和大 batch 的缩放规则配对用**：[81 篇](/blog/posts/ai-concepts-81-critical-batch-size/)量的是 batch 方向——超过临界 batch 每样本多花的算力；μP 量的是宽度方向——同一股 lr 在更宽的网络里一步挪得更远。两个方向的最优 lr 一起变，所以真正的模型形状/批大小搜索要把这两条一起考虑，只在宽度 32 上扫 lr 再直接沿用，在 SP 下就是这篇表里 0.4723 对 0.4550 那一行。

数据是 20 维合成高斯和两层 MLP、纯 numpy，不是 LLM 实测：真实模型的宽度缩放还牵着注意力头数、残差流宽度和 embedding 维度，μP 的渐近保证也要求宽度足够大、步数足够多；能搬的是「一步位移 ∝ 宽度·lr，抵掉它最优 lr 就不随宽度漂」这条机制和这套缩放表，不是 10 倍与 3.3 倍这两个具体数字。
