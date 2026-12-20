---
title: "成员推断：全局 loss 阈值在 1% 假阳性下只抓到 0.3% 的成员，逐样本影子基线抓 6.6%——整体 AUC 反而从 0.774 掉到 0.736"
description: "8 类高斯簇 32 维、两层 MLP 32→128→8、300 训练 / 1000 测试、3 个种子（纯 numpy 合成数据，非 LLM 实测）：300 个成员的 loss 全在 0.1 以下，可 1000 个非成员里也有 508 个；要压到 1% 假阳性，全局阈值得推到 loss < 2.4e-7，11 个名字里只有 1 个是真的（TPR 0.3%）。按 LiRA 思路用 24 个影子模型给每张样本算「没见过它时」的 loss 基线，s_z=(μ_out−L)/max(σ_out,0.02)：整体 AUC 从 0.774 掉到 0.736，1% 假阳性下却抓到 16 个成员（6.6%，26 人名单里 16 真，精度 62%）——那 16 个的 loss 是 0.007–0.019、μ_out 是 3.3–9.3，全局阈值看不见它们。训练集 100→1000 条，全局 AUC 从 0.909 掉到 0.639；weight decay 0.1 把 AUC 压到 0.631 同时测试准确率从 0.690 升到 0.725；label smoothing 0.1 反而把全局 AUC 抬到 0.878。"
pubDate: 2026-12-20
tags: ["AI核心概念", "成员推断", "隐私", "过拟合", "影子模型", "LiRA"]
difficulty: advanced
series: "ai-concepts"
seriesOrder: 118
slug: "ai-concepts-118-membership-inference"
---

> 1300 条同分布样本里，有 300 条是这个模型的训练集。
> 拿 loss 当分数：300 个成员全都落在 loss < 0.1 以内，可 1000 个非成员里也有 508 个在这个区间。
> 把假阳性率压到 1%，阈值得降到 loss < 2.4×10⁻⁷，名单上 11 个名字里只有 1 个是真的。
> 给每张样本配一份「它本该有多难」的基线再打分：同样 1% 假阳性，26 个名字里 16 个是真的——整体 AUC 却从 0.774 掉到 0.736。

**读这篇要会**：softmax 交叉熵的逐样本 loss / ROC 曲线与 AUC 怎么读 / 训练集与测试集的划分。

## 🎯 300 个成员藏在 1300 条同分布样本里

给一个训练好的模型，问「这条数据在不在它的训练集里」，这是成员推断（membership inference，Shokri 等 2017）。这里不训 LLM，搭一个能把每一步数字跑出来的玩具。

数据：8 类高斯簇、32 维，类均值等范数 2.5 且只在前 16 维有值（后 16 维纯噪声，模型得学会忽略）；300 条训练、1000 条测试。模型是 32→128→8 的 ReLU MLP，Adam lr 3e-3、batch 64、120 epoch，3 个随机种子。训练准确率 1.000，测试准确率 0.690（0.685 / 0.678 / 0.706）。攻击者手里有全部 1300 条（带标签）和模型的 logits，没有梯度也没有权重——这是 Shokri 等 2017 的黑盒设定，也是 LiRA（Carlini 等 2022）里「一份同分布样本池」的假设。这一段是合成高斯数据上的数值实验，不是 LLM 实测。

两种打分。第一种一条阈值管所有人：

```
L(x)    = -log p_θ(y | x)               逐样本交叉熵
s_global(x) = -L(x)
```

第二种是 LiRA 的简化版。先用 24 个影子模型（同数据、同架构，各在 1300 条里随机抽 300 条训练）给每张样本算一份基线：只取「没在训练集里见过它」的那些影子给出的 loss，记均值 μ_out、标准差 σ_out，然后

```
s_z(x) = ( μ_out(x) − L(x) ) / max( σ_out(x), 0.02 )
```

μ_out 的读法是「模型没背过这张样本时，它的 loss 会是多少」，也就是这张样本本身的难度；分母上那个 0.02 是防止 σ_out 接近 0 时把分数放大成噪声。

| 打分 | AUC | TPR@1% FPR | TPR@0.1% FPR |
|---|---|---|---|
| s_global（一条阈值） | 0.774 ± 0.002 | 0.3% | 0.0% |
| s_z（逐样本基线） | 0.736 ± 0.004 | 6.6% ± 0.9% | 2.1% ± 0.4% |

AUC 这一列 s_z 更差，1% 假阳性那一列好 22 倍。换成名单更直观：1300 条里允许冤枉 1%（10 条），s_global 交出的 11 个名字里 1 个是真的（精度 9%）；s_z 交出 26 个名字，16 个是真的（精度 62%）。

## 🔬 loss 的刻度是「难度 + 记忆」的乘积

先看一条阈值为什么定不下来。按 loss 把 1300 条分桶：

| loss 区间 | 样本 | 其中成员 | 成员占比 |
|---|---|---|---|
| [0, 1e-3) | 289 | 94 | 32.5% |
| [1e-3, 0.1) | 519 | 206 | 39.7% |
| [0.1, 1) | 199 | 0 | 0% |
| [1, 10) | 285 | 0 | 0% |

300 个成员一个不漏地落在 0.1 以下，但 0.1 这条线同时放进来 508 个非成员（50.8%）。要压到 1% 假阳性，阈值得走到 loss < 2.4×10⁻⁷ —— 成员 loss 的中位数是 0.0028，这条线比中位数低四个数量级，最后只捞到 1 个成员。

原因在分桶表最后两行：非成员里 285 个 loss 在 1 以上（模型压根没学会这类样本），另外 508 个在 0.1 以下（模型闭眼也能答对）。后一类是容易样本，loss 本来就该接近 0；成员里也有 94 个落在 [0, 1e-3)——被背下来的容易样本。同样一个 loss 0.0005，可能来自「这张图本来就会做」，也可能来自「这张图被背下来了」，loss 这一个数分不开这两件事。

影子模型做的事就是把「这张图本来有多难」单独量出来。以 seed 0 的 1% FPR 名单为例：

- s_global 抓到的那 1 个成员：loss = 0.0000，μ_out = 0.01。一个闭眼题，本来就不会错。
- s_z 抓到的 16 个成员：loss 在 0.0073–0.0192 之间，μ_out 在 3.29–9.28 之间。这 16 张样本，模型没见过它们时平均每次错 3~9 个 nats，见过之后只错 0.01。它们离全局阈值（2.4×10⁻⁷）差两个数量级，s_global 永远看不见。

按 μ_out 三分位把样本分三层，这个换位看得更清楚：

| μ_out 分层 | n | 成员 | AUC s_global | AUC s_z |
|---|---|---|---|---|
| easy | 429 | 107 | 0.602 | 0.639 |
| mid | 442 | 106 | 0.868 | 0.755 |
| hard | 429 | 87 | 0.997 | 0.883 |

难层里 s_global 的 0.997 已经接近完美，s_z 用 σ_out 一除把它压到 0.883；换来的是容易层和整条 ROC 的尾部。所以这不是「谁的 AUC 高」的问题：AUC 是对整张 ROC 求平均，攻击者操作的却是 1% 假阳性那一小块。s_global 在 50% 假阳性处召回 100%，到了 1% 假阳性只剩 1/300；s_z 的排序在难度方向上被拉平，AUC 掉了，但最前面那 26 个位置能挤进 16 个成员。

## 🏗️ 泄漏随过拟合走，也随正则化降

把训练集大小换掉（每档重新抽池子，只看 s_global）：

| 训练样本 | 测试准确率 | 成员 / 非成员 loss | AUC |
|---|---|---|---|
| 100 | 0.623 | 0.0058 / 1.23 | 0.909 |
| 300 | 0.678 | 0.0054 / 1.27 | 0.742 |
| 1000 | 0.735 | 0.0030 / 1.32 | 0.639 |

训练数据从 100 加到 1000，测试准确率从 0.623 涨到 0.735，攻击的 AUC 却从 0.909 掉到 0.639——模型看得越准，属于单张样本的那部分记忆占比越小。Yeom 等 2018 把这条关系做成了形式化结果：过拟合足以让成员推断成立（充分），但并非必要。LiRA 论文里还有一个反直觉的观察：CIFAR-10 上测试准确率 90% 的模型，在低假阳性端比 ImageNet 上 65% 的模型更好打。

再动训练侧的旋钮（3 个种子均值，s_z 的 1% FPR 那一列一起给）：

| 做法 | 训练准确率 | 测试准确率 | AUC s_global | AUC s_z | TPR@1% FPR |
|---|---|---|---|---|---|
| 无（120 epoch） | 1.000 | 0.690 | 0.774 | 0.736 | 6.6% |
| weight decay 0.03 | 0.984 | 0.713 | 0.670 | 0.593 | 2.0% |
| weight decay 0.1 | 0.892 | 0.725 | 0.631 | 0.518 | 1.2% |
| 梯度噪声 0.1 | 0.998 | 0.672 | 0.700 | 0.686 | 4.0% |
| 只跑 5 epoch | 0.823 | 0.596 | 0.648 | 0.550 | 1.1% |
| label smoothing 0.1 | 1.000 | 0.610 | 0.878 | 0.686 | 4.2% |

weight decay 是这张表里唯一双赢的：测试准确率从 0.690 升到 0.725，AUC 同时压到 0.631；λ=0.1 时训练准确率掉到 0.892，钳制开始妨碍模型把 300 条背到 0。梯度噪声 0.1 是 DP-SGD 的粗糙手动版：压下来一点（0.736 → 0.686），代价是 0.018 的准确率。只跑 5 epoch 也压得住，代价是准确率掉 9 个点。label smoothing 那一行要单独说：它把成员 loss 从 0 顶到 0.3 附近，不再和容易的非成员挤在 0 上，所以 s_global 的 AUC 反而涨到 0.878——它压低了低假阳性端的 s_z（6.6% → 4.2%），却付出 8 个点的准确率。只看 AUC 一个数字，会得出「标签平滑让泄漏变严重」的结论。

## 💻 最小复现

跑一遍：合成数据 → 训练一个 32→128→8 MLP → 24 个影子模型 → 比 s_global 与 s_z。完整脚本（含分桶、分层、过拟合轴与正则化对照）在 [demos/ai-concepts-118-membership-inference.py](https://github.com/shenlv7/blog/blob/main/demos/ai-concepts-118-membership-inference.py)。

```python
import numpy as np

D, K, H, NT = 32, 8, 128, 300
_r = np.random.default_rng(7)
MU = _r.normal(size=(K, D)); MU[:, 16:] = 0
MU = MU / np.linalg.norm(MU, axis=1, keepdims=True) * 2.5          # 类均值只在 16 维有信号

def sample(n, seed):
    g = np.random.default_rng(seed); y = g.integers(0, K, n)
    return (MU[y] + g.normal(size=(n, D))).astype(np.float32), y

Xtr, ytr = sample(NT, 11); Xte, yte = sample(1000, 12)
Xp, yp = np.concatenate([Xtr, Xte]), np.concatenate([ytr, yte])
ismem = np.zeros(len(Xp), bool); ismem[:NT] = True

def logp(z):
    z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))

def train(X, y, seed, ep=120, lr=3e-3, bs=64):
    g = np.random.default_rng(seed)
    W1 = (g.normal(size=(D, H)) * np.sqrt(2 / D)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (g.normal(size=(H, K)) * np.sqrt(2 / H)).astype(np.float32); b2 = np.zeros(K, np.float32)
    ps = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in ps]; v = [np.zeros_like(p) for p in ps]; t = 0
    for e in range(ep):
        perm = np.random.default_rng(seed * 1000 + e).permutation(len(X))
        for i in range(0, len(X), bs):
            xb, yb = X[perm[i:i + bs]], y[perm[i:i + bs]]
            h = np.maximum(xb @ W1 + b1, 0); pr = np.exp(logp(h @ W2 + b2))
            gr = pr / len(xb); gr[np.arange(len(yb)), yb] -= 1 / len(xb)
            gW2, gb2 = h.T @ gr, gr.sum(0); gh = (gr @ W2.T) * (h > 0)
            grads = [xb.T @ gh, gh.sum(0), gW2, gb2]; t += 1
            for k, (p, gg) in enumerate(zip(ps, grads)):
                m[k] = .9 * m[k] + .1 * gg; v[k] = .999 * v[k] + .001 * gg * gg
                p -= lr * (m[k] / (1 - .9 ** t)) / (np.sqrt(v[k] / (1 - .999 ** t)) + 1e-8)
    return ps

def nll(ps, X, y):
    W1, b1, W2, b2 = ps
    return -logp(np.maximum(X @ W1 + b1, 0) @ W2 + b2)[np.arange(len(y)), y]

def auc(s, l):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = l.sum(); return (r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(l) - n1))

S = 24
inm = np.zeros((S, len(Xp)), bool); Lsh = np.zeros((S, len(Xp)))
for s in range(S):
    idx = np.random.default_rng(100 + s).choice(len(Xp), NT, replace=False)
    inm[s, idx] = True; Lsh[s] = nll(train(Xp[idx], yp[idx], 50 + s), Xp, yp)
mu = np.array([Lsh[~inm[:, i], i].mean() for i in range(len(Xp))])
sd = np.array([Lsh[~inm[:, i], i].std() for i in range(len(Xp))])

tgt = train(Xtr, ytr, 0); L = nll(tgt, Xp, yp)
g, z = -L, (mu - L) / np.maximum(sd, .02)
for nm, sc in [('global', g), ('shadow-z', z)]:
    thr = np.quantile(sc[~ismem], .99)
    print(f'{nm:9s} AUC {auc(sc, ismem):.3f}  TPR@1%FPR {(sc[ismem] > thr).mean():.3f}')
```

```text
global    AUC 0.777  TPR@1%FPR 0.003
shadow-z  AUC 0.739  TPR@1%FPR 0.053
```

## 💡 落到 LLM 和工程上

- **谱系**：Shokri 等 2017（*Membership Inference Attacks Against Machine Learning Models*，IEEE S&P，arXiv:1610.05820）把影子模型引入成员推断；Yeom 等 2018（*Privacy Risk in Machine Learning*，CSF，arXiv:1709.01604）证明过拟合是充分条件而非必要条件；Carlini 等 2022 的 LiRA（*Membership Inference Attacks From First Principles*，IEEE S&P，arXiv:2112.03570）把主指标换成低假阳性率下的 TPR，摘要里直接写「多数既有攻击在这个口径下表现很差」，正文里 LOSS attack 在 FPR=0.1% 处的 TPR 是 0%——这篇的两种打分就是这两条路线在玩具上的最小对照。
- **LLM 上的版本**：文本上的成员推断通常把「loss」换成每个 token 的平均 log 概率或困惑度，还要加一层 tokenizer 扰动（同一条文本在不同分词器下长度不同）。更近的一类不满足于「在不在」，而是「能不能抽出来」：Carlini 等 2021（arXiv:2012.07805）从 GPT-2 里逐字抽回训练数据，重复出现的长字符串被写得最死；2023 年的 *Quantifying Memorization Across Neural Language Models*（ICLR，arXiv:2202.07646）报告记忆量随模型规模、数据重复次数上升。对工程的含义一样：一个在公开语料上训过的模型，「能背出某句话」就已经是成员身份的证据。
- **和 66 篇的分工**：DP-SGD 是唯一给出可证明上界的防守（每步裁梯度 + 加噪），代价是准确率和算力；这里的梯度噪声只是它的手动简化版。66 的读数是「噪声开到 8 倍，ε 从 15.6 降到 1.17，准确率只掉 2.6 个点」，预算怎么换算要回去看那篇。
- **和 115 / 108 / 101 的关系**：115 里模型最后会去背 400 条错标——那批被背得最死的错标恰是成员推断的最好目标（loss 低、μ_out 高，s_z 一抓一个准）；108 问「删掉一条后模型该忘多少」，成员推断是它的对偶问题；101 的投毒用「训练时埋触发词」，成员身份本身就是攻击者想要的东西。四条线指向同一个量：**模型对单张训练样本的记忆强度**。
- **工程建议**：（1）报成员推断强度时 AUC 和 TPR@低 FPR 一起报，只看 AUC 会得到相反结论（这张表里 label smoothing 就是例子）；（2）打分不要用一条阈值切所有样本，按「对每个样本校准」的思路写；（3）数据敏感时把 weight decay、数据量、训练轮数当隐私旋钮，选超参时把 TPR@1% FPR 放进指标表；（4）要给外部保证就上 DP，并在目标 ε 下报准确率。

数据是 8 个高斯簇和两层 MLP、纯 numpy，不是 LLM 实测：能复现的是「loss 的绝对刻度混了难度和记忆、逐样本基线只在低假阳性端赢、泄漏量随训练集大小和正则化走」这几条机制，不是 0.774 / 6.6% 这些具体数字。
