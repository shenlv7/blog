---
title: "模型先学会干净的 1600 条，再去背 400 条错标：等它背完，测试集从 97.9% 掉到 79.6%"
description: "纯 numpy 合成二分类（20 维 / 2000 训练 / 20% 标签翻转 / 5 个种子，非 LLM 实测）：第 200 步测试集 97.88%，400 条错标的 loss 比干净样本高 7.2 倍，单看 loss 就能把错标挑出来（AUC 0.9969）；跑到 6000 步，模型把 400 条错标拟合到 98.5%、干净样本 99.9%，测试集掉到 79.63%，loss 的识别力缩到 AUC 0.7708。用第 200 步的 loss 筛掉 19%（抓出 367.6/400 条错标，只误伤 12.4 条干净样本）再重训，测试 98.95%；等收敛后再用同样比例筛，只抓出 168.8 条错标、误伤 211.2 条干净样本，重训只有 85.14%。"
pubDate: 2026-12-17
tags: ["AI核心概念", "标签噪声", "记忆化", "early learning", "小损失筛选", "数据清洗", "MLP"]
difficulty: intermediate
series: "ai-concepts"
seriesOrder: 115
slug: "ai-concepts-115-label-noise-memorization"
---

> 20% 的标签被随机翻转，模型第 200 步就把干净的 1600 条基本学会，测试集 97.9%。
> 训练损失还能再降——办法是把剩下 400 条错标一个个记住。跑到 6000 步，错标拟合率从 4.5% 涨到 98.5%，测试集掉到 79.6%。
> 用第 200 步的 loss 筛错标，能从 400 条里抓出 367.6 条；等它背完再用 loss 筛，只抓得到 168.8 条，还顺手扔掉 211 条干净样本。

**读这篇要会**：softmax + 交叉熵 / Adam 更新大意 / 训练集与验证集的基本区别。

## 🎯 两个时刻，同一个模型

数据只有两团：20 维空间里两个高斯簇，中心在 ±μ，‖μ‖ = 1.1×√10 ≈ 3.48（σ=1）。2000 条训练、4000 条干净测试，训练集里随机挑 20%（400 条）把标签翻成另一类。模型是 20→64→2 的两层 MLP，1,474 个参数——比训练样本数还少——Adam 学习率 3e-3、batch 128、跑 6000 步，5 个种子取平均。

| 时刻 | 干净测试集 | 400 条错标的拟合率 | loss（干净 / 错标） | loss 识别错标的 AUC |
|---|---|---|---|---|
| 第 200 步 | 97.88% | 4.45% | 0.215 / 1.554 | 0.9969 |
| 第 6000 步 | 79.63% | 98.53% | 0.035 / 0.116 | 0.7708 |

第 200 步那个模型基本是对的：干净样本训练准确率 98.7%，干净测试 97.9%（这份数据的贝叶斯上限是 99.97%：两类等先验、各向同性 σ=1 时 `P_err = Φ(−‖μ‖/σ) = Φ(−3.48) ≈ 0.025%`）；对 400 条被翻转的样本，95.5% 预测的仍是原标签，所以「按噪声标签算的拟合率」只有 4.45%。到第 6000 步，训练集被完全拟合：干净样本 99.9%、错标 98.5%，测试集掉了 18 个百分点。

## 🔬 梯度先找能泛化的方向，剩下的自由度才去背单条

分开两个簇只需要一个方向：μ。交叉熵对权重的梯度是 `(p − y)·x`；早期所有样本的梯度都指向同一个方向（两类均值差），几百步就学会，测试精度顶到 97.9%。这时 400 条错标的 loss 还高达 1.55，因为它们把权重往反方向拉；但干净的 1600 条占 80%，合起来的净方向是对的。

问题在于训练损失还能降。当干净样本的 loss 已经压到 0.2 以下，继续降低总损失最省力的办法，是把判决边界在 400 个错标点周围局部掰弯——每个点只需要一个小凸起，20 维空间里有足够方向可用。1,474 个参数对 2,000 个样本，按双下降（见 [64 篇](/blog/posts/ai-concepts-64-double-descent/)）的说法，过参数化的网络能插值任意标签；而 SGD 的偏好是先把可泛化的结构学出来，之后才动用多余自由度去记个例。Arpit 等人在 2017 年（ICML，*A Closer Look at Memorization in Deep Networks*）在图像网络上就量到了这个顺序：网络优先学简单、可泛化的模式，之后才去背噪声；适当调过的显式正则化（如 dropout）能把对噪声集的拟合打下去，同时不伤真实数据的泛化。这份 20 维高斯实验只是把时间尺度和容量压到了 30 秒、1474 个参数。

所以「训练集准确率贴近 100%」有两种来源：一种是学对了（测试 97.9%），一种是背下来了（测试 79.6%）。只看训练 loss，两者长一个样。

## 🏗️ loss 的识别力有保质期

小损失筛选（small-loss trick）是噪声标签学习里的老办法：错标样本的 loss 通常更大，挑低 loss 的样本重训，或者让两个网络互相选（co-teaching，Han 等，NeurIPS 2018；AUM 排序，Pleiss 等，NeurIPS 2020）。这篇的实测把它的**时间窗口**量了出来：

- **第 200 步筛**：丢掉 loss 最高的 19%（380 条），里面 367.6 条是错标、只误伤 12.4 条干净样本，漏掉 32.4 条错标。用剩下 1,620 条从零重训，测试集 **98.95%**，比早停（97.88%）还高，离贝叶斯上限只差 1 个点——残留在数据里的噪声只有 12.4/1620 ≈ 0.77%。
- **第 6000 步筛**：同样丢 19%，只丢掉 168.8 条错标，误伤 **211.2 条干净样本**。原因很直接：模型已经把 400 条错标的 loss 压到 0.116，而一些长在边界附近、本来就难分的干净样本 loss 还在 0.1 以上，两者混在同一档里。重训结果 85.14%，比早期筛差 13.8 个点，比原始早停也差 12.8 个点。

机制一句话：**loss 衡量的是「还没学会」，不是「对不对」**。早期它和「这是错标」高度重合（AUC 0.997）；后期它衡量的是「边界难不难」（AUC 0.771）。任何拿 loss 做清洗、加权、拒绝采样的流程，读数都应该在 early checkpoint 上取；收敛后才筛，筛出来的是难样本，不是错样本。

## 💻 最小复现

单种子版本如下，输出就是上表 seed 0 那一行。完整脚本（5 种子 + 两套筛选重训 + AUC 算法）在 [demos/ai-concepts-115-label-noise-memorization.py](https://github.com/shenlv7/blog/blob/main/demos/ai-concepts-115-label-noise-memorization.py)。

```python
import numpy as np

D, N, NOISE = 20, 2000, 0.20
rng = np.random.default_rng(0)                                    # 数据
mu = np.zeros(D); mu[:D // 2] = 1.1
X = np.vstack([rng.normal(size=(N // 2, D)) + mu, rng.normal(size=(N // 2, D)) - mu]).astype(np.float32)
y = np.array([0] * (N // 2) + [1] * (N // 2))
Xte = np.vstack([rng.normal(size=(2000, D)) + mu, rng.normal(size=(2000, D)) - mu]).astype(np.float32)
yte = np.array([0] * 2000 + [1] * 2000)
flip = rng.random(N) < NOISE; yn = y.copy(); yn[flip] ^= 1      # 20% 标签被翻转

rng = np.random.default_rng(777)                                  # 模型
H = 64
W1 = (rng.normal(size=(D, H)) * np.sqrt(2 / D)).astype(np.float32); b1 = np.zeros(H, np.float32)
W2 = (rng.normal(size=(H, 2)) * np.sqrt(2 / H)).astype(np.float32); b2 = np.zeros(2, np.float32)
ps = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]; t = 0

def stats():
    h = np.maximum(X @ W1 + b1, 0); lg = h @ W2 + b2
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(N), yn] + 1e-12)
    te = ((np.maximum(Xte @ W1 + b1, 0) @ W2 + b2).argmax(1) == yte).mean()
    return loss, float(loss[~flip].mean()), float(loss[flip].mean()), te

for step in range(1, 6001):
    bi = rng.integers(0, N, 128); x, yb = X[bi], yn[bi]
    h1 = x @ W1 + b1; r1 = np.maximum(h1, 0); lg = r1 @ W2 + b2; lg -= lg.max(1, keepdims=True)
    pr = np.exp(lg); pr /= pr.sum(1, keepdims=True); pr[np.arange(128), yb] -= 1; pr /= 128
    gW2 = r1.T @ pr; gb2 = pr.sum(0); gh = pr @ W2.T * (h1 > 0); gW1 = x.T @ gh; gb1 = gh.sum(0)
    t += 1
    for k, (p, g) in enumerate(zip(ps, [gW1, gb1, gW2, gb2])):
        m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
        p -= 3e-3 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    if step in (200, 6000):
        loss, lc, ln, te = stats()
        print(f"step {step}: test={te:.4f} loss clean={lc:.3f} noisy={ln:.3f}")
        if step == 200: early_loss = loss.copy()

keep = early_loss <= np.quantile(early_loss, 0.81)   # 第 200 步筛掉 loss 最高的 19%
print("dropped:", int((~keep & flip).sum()), "noisy /", int((~keep & ~flip).sum()), "clean")
```

```text
step 200: test=0.9900 loss clean=0.187 noisy=1.750
step 6000: test=0.8030 loss clean=0.032 noisy=0.104
dropped: 363 noisy / 17 clean
```

## 💡 落到 LLM 上

- **微调数据清洗**：错标、漏标、模型生成混进来的脏标签，应该在 early checkpoint 上按 loss 筛，而不是等训完。只能看终点的 loss 时，就得换成 AUM 这类看整段训练轨迹的统计量——它记录样本从没学会到学会的 margin 路径，不是终点的读数。
- **重复数据会加速记忆**：Carlini 等 2023（ICLR，*Quantifying Memorization Across Neural Language Models*）在语言模型上量到，记忆量随模型规模、单条样本的重复次数一起涨。这和 [63 篇](/blog/posts/ai-concepts-63-corpus-dedup-minhash/)的语料去重是同一枚硬币：去重省算力，也减少模型被少数样本带偏的机会。
- **早停是正则化**：把这里 6000 步砍到 200 步，测试集多 18 个点。对大模型，早停、权重衰减、较小学习率的作用同理——Arpit 的结论是显式正则化压的是对噪声的拟合，不是对真实模式的拟合。
- **和 [66 篇](/blog/posts/ai-concepts-66-dp-sgd/)的成员推断 AUC 0.51 对得上**：那套设置里成员/非成员的 loss 是 0.205 / 0.238（差 0.033），模型根本没记住；这篇第 6000 步的 loss 差是 0.035 / 0.116（3.3 倍，方向还反了——被背下来的错标 loss 反而更低）。成员推断看的也是逐样本 loss 落差的形状，不是绝对值。

这些数字来自 20 维合成高斯和 1,474 个参数的 MLP、纯 numpy，不是 LLM 实测：真实大模型的标签噪声更结构化（标注者偏好、模板偏差），容量大几个数量级，early-learning 的时间尺度也完全不同。能搬的是「先学可泛化方向、再记个例」这个顺序，以及「loss 的判别力只在早期有效」这条操作结论，不是 97.9 / 79.6 这两个具体基线。
