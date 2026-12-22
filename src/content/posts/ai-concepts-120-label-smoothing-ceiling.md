---
title: "把正确类目标从 1.00 压到 0.91：置信度被钉在 0.90 以下，干净数据上 ECE 从 0.018 涨到 0.168，20% 噪声上从 0.207 降到 0.033"
description: "纯 numpy 两层 MLP（10 类高斯簇、32 维输入、64 隐层、1500 步全批 Adam）复刻标签平滑：ε=0.1 把正确类目标压到 0.91、错误类各 0.01，logit 间距天花板 ln(0.91/0.01)=4.51、loss 下限 0.500（3000 步实测 loss 0.529、训练集平均最大概率 0.897 贴着墙、gap p90 4.21）；对照组 ε=0 的间距从 10.5 一路涨到 16.9 不封顶。干净档：测试准确率 0.962→0.939，平均置信度 0.979→0.771，ECE 0.018→0.168（差 9.3 倍）；20% 错标档：准确率 0.709→0.656，置信度 0.916→0.683，ECE 0.207→0.033（好 6.3 倍）——同一根 0.91 的锚，准确率在它上方就欠自信、在它下方就变校准。"
pubDate: 2026-12-22
tags: ["AI核心概念", "标签平滑", "Label Smoothing", "校准", "ECE", "正则化"]
difficulty: advanced
series: "ai-concepts"
seriesOrder: 120
slug: "ai-concepts-120-label-smoothing-ceiling"
---

> one-hot 标签要求模型对正确类押 100%，交叉熵的最优解把 logit 推向正无穷。
> 标签平滑把它改成 0.91（K=10、ε=0.1），于是「正确类 − 次大类」的 logit 间距被锁死在一个 4.51 的天花板下，loss 也再也到不了 0。
> 这条天花板在干净数据上让 ECE 从 0.018 涨到 0.168，校准差了 9.3 倍；
> 同九行代码，在 20% 错标的数据上让 ECE 从 0.207 降到 0.033，好了 6.3 倍——差别只在准确率落在这根 0.91 线的哪一侧。

**读这篇要会**：softmax 与交叉熵 / 两层 MLP 的前向与反向 / ECE（期望校准误差）的定义 / logit 与概率的换算。

## 🎯 标签平滑改的是目标分布，不是模型

标签平滑（label smoothing）在 Szegedy 等人的《Rethinking the Inception Architecture for Computer Vision》（CVPR 2016）里被用来训 Inception-v3，做法只有一行：把 one-hot 目标换成「正确类留 1−ε，剩下 ε 均分给所有类」。

```
T_i = (1 − ε)·[i = y] + ε / K        K 是类别数，y 是样本的真实类
```

ε=0.1、K=10 时，正确类的目标概率是 0.9 + 0.01 = 0.91，其余 9 类各 0.01。交叉熵的唯一极小点就是 p = T，所以模型学到的分布也被钉住：正确类只能到 0.91，错误类不能低于 0.01。取对数，正确类与任意错误类的 logit 差有硬上限：

```
gap_max = ln( (1 − ε + ε/K) / (ε/K) ) = ln( 1 + K(1 − ε)/ε )
K=10, ε=0.1  →  ln(91)  = 4.51
K=1000, ε=0.1 → ln(9001) = 9.11
```

loss 也因此有一个下界，因为即使 p = T 也不为 0：

```
L_min = −(1 − ε + ε/K)·ln(1 − ε + ε/K) − (K−1)·(ε/K)·ln(ε/K)
K=10, ε=0.1  → 0.500        K=1000, ε=0.1 → 1.015
```

三个数都值得念一遍：**0.91、4.51、0.500**。K=10 的十个类任务里，logit 间距天花板只有 4.51，而 one-hot 训练下「模型越确定、logit 越大、梯度越接近 0」这条路直接被切断了——平滑之后正确样本的梯度 p − T 永远不为零，模型对「已经很确定」的样本也一直挨着推力，只是不能再往前推。ImageNet 那种 K=1000 的任务里天花板宽到 9.11，所以标签平滑在大词表上更像温和正则，在 10 类任务上更像一道硬墙。

## 🔬 实验：10 类高斯簇 + 两层 MLP，四组对照

数据是 10 个类别的 32 维高斯簇（每类均值 ~N(0, 0.8²)，样本噪声 σ=1），每类 120 条训练、400 条测试。模型 32→64 ReLU→10，全批 Adam，lr=3e-3，1500 步，同一个初始化种子。四组：ε∈{0, 0.1} × 标签噪声 ∈ {0%, 20%}（20% 那一档随机把标签翻成另一个类）。指标除准确率外还有两个：

```
ECE = Σ_m (|B_m| / n) · | acc(B_m) − conf(B_m) |     按最大概率分 15 个桶，conf 是桶内平均置信度
gap = z[y] − max_{i≠y} z[i]                          正确类 logit 减次大类 logit，取平均
```

| ε | 标签噪声 | 训练准确率* | 测试准确率 | ECE | 平均置信度 | 平均 gap |
|---|---|---|---|---|---|---|
| 0.0 | 0% | 1.000 | 0.962 | **0.018** | 0.979 | 11.64 |
| 0.1 | 0% | 1.000 | 0.939 | **0.168** | 0.771 | 2.76 |
| 0.0 | 20% | 0.792 | 0.709 | **0.207** | 0.916 | 5.28 |
| 0.1 | 20% | 0.792 | 0.656 | **0.033** | 0.683 | 1.33 |

*训练准确率按干净标签算；20% 噪声那两组的记忆上限是 0.800，两条都到 0.792，说明错标已经被背下来了，差别全在测试集上。

两条读法：

**干净档，平滑亏了。** 测试准确率掉 2.3 个点（0.962→0.939），ECE 涨 9.3 倍（0.018→0.168）。看置信度那一列就明白：模型把 0.939 的准确率配了 0.771 的平均置信度，欠自信 17 个点。gap 从 11.64 压到 2.76，正对着 4.51 的天花板。

**噪声档，平滑赚了。** 同样 20% 错标，不平滑的模型把错误标签也押到 0.916 的置信度，ECE 0.207；平滑版置信度 0.683 对着 0.709 的准确率，ECE 0.033，好 6.3 倍——但准确率还低了 5.3 个点。这两件事必须分开说，下面一节拆。

## 🏗️ 0.91 这条线：同一根锚，两侧结果相反

把上面四行按「准确率在 0.91 上还是下」重排，规律立现：

- 准确率 0.939 **高于** 0.91 → 平滑把置信度压到 0.771，欠自信，ECE 变差；
- 准确率 0.709 **低于** 0.91 → 不平滑时置信度 0.916 严重过自信，平滑压到 0.683，ECE 变好。

ECE 量的是「置信度离准确率多远」。标签平滑做的事情只有一件：把置信度往 1 − ε + ε/K = 0.91 拽。所以它能不能改善校准，取决于真实准确率落在 0.91 的哪一侧——这不是平滑的性质变了，是模型和数据的过/欠自信方向变了。Müller 等（NeurIPS 2019，*When Does Label Smoothing Help?*）在 ImageNet 的 ResNet 上报告平滑改善校准，那批模型是过自信的（准确率远低于置信度），锚在它们上方；这篇的小网络测试准确率 0.94，锚在下方，于是方向反过来。

同一个数还解释了噪声档的准确率损失：平滑等价于在标签上再叠一层对称噪声（ε=0.1、K=10 就是每类 1% 的质量被摊到别的类，见 Lukasik 等，ICML 2020，*Does Label Smoothing Mitigate Label Noise?*）。干净档付 2.3 个点准确率买的是「错误标签也只能押到 0.91 附近」；噪声档这 5.3 个点搭进去，这台 64 宽、1500 步的两层小网没赚回来。Lukasik 在 CIFAR-10/100 上报的是「与 loss correction 打平、噪声下略有收益」，口径是「有竞争力」而非「抗噪开关」；差别在容量、训练长度和 ε 有没有调——至少默认 ε=0.1 不能当抗噪的万能药。Müller 那篇还报告了一个副产品：用平滑过的模型当教师做蒸馏，学生准确率反而更低，因为平滑压缩了 logit 之间的相对差，也就是 Hinton 说的暗知识。

## 🏗️ 天花板是真的：3000 步贴着 4.51 上不去，不平滑那组一直在涨

把 ε=0.1 跑到 3000 步，在训练集（它已经 1.000 拟合）上量：

| 量 | ε=0.1 实测 | 理论值 |
|---|---|---|
| 训练 loss | 0.529 | 下限 0.500 |
| 平均最大概率 | 0.897 | 目标 0.910 |
| gap 均值 / p90 | 3.61 / 4.21 | 天花板 4.51 |

对照组 ε=0，同一份数据同一个种子：1000 步时测试 gap 10.47，3000 步 13.89，6000 步 16.89，训练集上 gap 中位数 13.86、p90 23.76，置信度 1.000——没有上限，没人在管它。平滑组的 gap 分布 p90 卡在 4.21，从没越过 4.51；loss 停在 0.529，离 0.500 的下限差 0.029。**这不是「训练没收敛」，是收敛点本身就在那面墙上。**

顺带一个推论：常规技巧里那些「训练 loss 降到 0.01 以下」的曲线，在开了 ε=0.1 之后根本不可能出现；看到 loss 停在 0.5 附近先算一下 L_min，别当成 bug。

## 💻 可运行 Demo

完整脚本 115 行（多一段 3000 步的天花板检查），numpy 单文件，CPU 约 40 秒：[demos/120-label-smoothing-ceiling.py](https://github.com/shenlv7/blog/blob/main/demos/120-label-smoothing-ceiling.py)。下面贴它的主体（76 行，去掉注释与一个辅助函数，跑出来就是上面那张表）：

```python
"""120 · 标签平滑的 0.91 天花板 —— 10 类高斯簇 + 两层 MLP"""
import numpy as np

K, D, HID = 10, 32, 64


def make_data(n_per=120, noise_frac=0.0, seed=0):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, 1.0, (K, D)) * 0.8
    Xtr = np.vstack([mu[k] + rng.normal(0, 1.0, (n_per, D)) for k in range(K)]).astype(np.float32)
    ytr = np.repeat(np.arange(K), n_per)
    Xte = np.vstack([mu[k] + rng.normal(0, 1.0, (400, D)) for k in range(K)]).astype(np.float32)
    yte = np.repeat(np.arange(K), 400)
    if noise_frac > 0:
        flip = rng.random(len(ytr)) < noise_frac
        ytr = ytr.copy()
        ytr[flip] = (ytr[flip] + rng.integers(1, K, flip.sum())) % K
    return Xtr, ytr, Xte, yte, np.repeat(np.arange(K), n_per)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True), z


def train(X, y, eps=0.0, steps=1500, lr=3e-3, seed=3):
    rng = np.random.default_rng(seed)
    P = [rng.normal(0, np.sqrt(2 / D), (D, HID)).astype(np.float32), np.zeros(HID, np.float32),
         rng.normal(0, np.sqrt(2 / HID), (HID, K)).astype(np.float32), np.zeros(K, np.float32)]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    T = np.full((len(X), K), eps / K, np.float32)
    T[np.arange(len(X)), y] += 1 - eps              # (1-ε) 留在正确类，ε 均分给 K 个类
    for t in range(1, steps + 1):
        pre = X @ P[0] + P[1]
        h = np.maximum(pre, 0)
        p, z = softmax(h @ P[2] + P[3])
        dz = (p - T) / len(X)
        gW2, gb2 = h.T @ dz, dz.sum(0)
        dh = dz @ P[2].T
        dh[pre <= 0] = 0
        gW1, gb1 = X.T @ dh, dh.sum(0)
        for i, g in enumerate([gW1, gb1, gW2, gb2]):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return P


def ece(p, y, bins=15):
    conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            tot += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return tot


def report(P, X, y, y_check=None):
    p, z = softmax(np.maximum(X @ P[0] + P[1], 0) @ P[2] + P[3])
    gap = z[np.arange(len(y)), y] - np.sort(z, 1)[:, -2]      # 正确类 vs 次大类
    y_chk = y if y_check is None else y_check
    return (p.argmax(1) == y_chk).mean(), ece(p, y), p.max(1).mean(), gap.mean()


for noise in (0.0, 0.2):
    for eps in (0.0, 0.1):
        Xtr, ytr, Xte, yte, yclean = make_data(noise_frac=noise, seed=7 if noise == 0 else 11)
        P = train(Xtr, ytr, eps=eps)
        tr = report(P, Xtr, ytr, yclean)
        te = report(P, Xte, yte)
        print(f"eps={eps:.1f} noise={noise:.1f} acc_tr={tr[0]:.3f} acc_te={te[0]:.3f} "
              f"ECE={te[1]:.3f} conf={te[2]:.3f} gap={te[3]:.2f}")
```

本机真实输出：

```
eps=0.0 noise=0.0 acc_tr=1.000 acc_te=0.962 ECE=0.018 conf=0.979 gap=11.64
eps=0.1 noise=0.0 acc_tr=1.000 acc_te=0.939 ECE=0.168 conf=0.771 gap=2.76
eps=0.0 noise=0.2 acc_tr=0.792 acc_te=0.709 ECE=0.207 conf=0.916 gap=5.28
eps=0.1 noise=0.2 acc_tr=0.792 acc_te=0.656 ECE=0.033 conf=0.683 gap=1.33

eps=0.1 / 3000 步：训练 loss 0.529（下限 0.500），train gap 均值 3.61 / p90 4.21（天花板 4.50），
train 平均最大概率 0.897（目标 0.910）
```

`eps=0` 的 gap 在 6000 步时已经涨到 16.89，置信度 1.000，测试准确率反而从 0.962 慢慢滑到 0.958；`eps=0.1` 停在 4.5 以下不再动，测试准确率却一路从 0.942 滑到 0.920——平滑不阻止过拟合，只阻止 logit 无限膨胀。

## 💡 该用、不该用

- **想要校准，先看模型过不过自信。** 准确率低于置信度（大模型、少数据、难任务）时，ε=0.1 是一根向下拽的锚，值得试；准确率本来就在 0.9 以上且训练不充分时，平滑会把你拉到欠自信，ECE 可能变差一个数量级。
- **loss 的地板要算。** K=10、ε=0.1 时 loss 永远 ≥ 0.500；K=1000 时 ≥ 1.015。训练日志里看到 loss 卡在这个高度，先减掉 L_min 再谈收敛。
- **别拿平滑当抗噪开关。** 它等价于注入对称标签噪声，20% 错标下这台小网的测试准确率掉了 5.3 个点。要抗噪，标签清洗和 loss 修正（对噪声建模后除偏）的方向更直接。
- **蒸馏前关掉它。** 平滑过的教师 logit 相对差被压缩，学生学不到暗知识。
- **0.91 这个数会跟着 K 走。** K=10 时是 0.91，K=1000 时是 0.9001；天花板从 4.51 放宽到 9.11——所以「ε=0.1」在不同词表大小下根本不是同一种强度。
