#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ai-evolution 补遗二 (2013 word2vec) demo
1) 成本账：全 softmax / 层次 softmax(Huffman) / 负采样 的每对训练样本乘加次数
2) 负采样目标函数与梯度：数值差分核对
3) 本机真训 skip-gram + 负采样（numpy，无框架）：
   聚类效果 + 类比题准确率 + 关系向量一致性（都在合成语料上实测）
用法: /usr/bin/python3 ai-evolution-b2-2013-word2vec.py
"""
import numpy as np
from collections import deque, Counter

sig = lambda x: 1.0 / (1.0 + np.exp(-x))
def say(s=""):
    print(s)

# ----------------------------------------------------------------------
# 1) 成本账
# ----------------------------------------------------------------------
def huffman_cost(freqs):
    """两队列法 O(n)：Huffman 树的加权外部路径长度 sum(f_i * len_i)。freqs 升序、已归一化。"""
    q1, q2 = deque(freqs), deque()
    total = 0.0
    while len(q1) + len(q2) > 1:
        def pop():
            if q1 and (not q2 or q1[0] <= q2[0]):
                return q1.popleft()
            return q2.popleft()
        s = pop() + pop()
        total += s
        q2.append(s)
    return total

def part1():
    V, D, t = 692_000, 300, 1e-5   # 692K 是 1310.4546 的词表大小（出现 ≥5 次）
    say("=" * 72)
    say("1) 成本账：V=692,000（1310.4546 词表），D=300，子采样阈值 t=1e-5")
    say("=" * 72)
    say(f"参数量：输入矩阵 V*D = {V*D/1e6:.1f}M，输出矩阵同尺寸 -> 2VD = {2*V*D/1e6:.1f}M")
    say(f"全 softmax：每对 (中心, 上下文) 要做 V={V:,} 次点积 -> {V*D/1e6:.1f}M 次乘加")

    f = 1.0 / np.arange(1, V + 1, dtype=np.float64); f /= f.sum()   # Zipf(1) 示意
    bits = huffman_cost(list(f))
    say(f"Huffman 层次 softmax：Zipf(1) 示意分布下平均码长 {bits:.2f} 位，"
        f"平衡树 log2(V)={np.log2(V):.2f} 位 —— 几乎没省")
    say(f"  论文在 100 万词表、真实语料上量到的加速约 2 倍（≈10 位）"
        f"-> {10*D/1e3:.1f}K 次乘加；省多少取决于词频有多偏斜")
    say(f"负采样 k=5：每对样本 (1+5) 次点积 -> {6*D/1e3:.1f}K 次乘加")

    keep = np.minimum(1.0, np.sqrt(t / f))
    say(f"子采样 P(丢弃)=1-sqrt(t/f)：Zipf(1) 示意下 token 保留 {100*(f*keep).sum():.1f}%，"
        f"最高频词(占比 {100*f[0]:.1f}%) 保留 {100*keep[0]:.2f}%")
    say("1310.4546 表 1（10 亿词新闻语料，300 维 skip-gram）：")
    say("  方法          无子采样             t=1e-5 子采样")
    say("  NEG-5       38 min / 59%        14 min / 60%")
    say("  NEG-15      97 min / 61%        36 min / 61%")
    say("  HS-Huffman  41 min / 47%        21 min / 55%")
    say("  词表 692K，模型 300 维，噪声分布 U(w)^0.75，上下文窗口 5")

# ----------------------------------------------------------------------
# 2) 负采样目标函数：梯度数值差分
# ----------------------------------------------------------------------
def part2():
    say()
    say("=" * 72)
    say("2) 负采样目标函数与梯度：中心差分核对 (eps=1e-6)")
    say("=" * 72)
    rng = np.random.default_rng(0)
    D, K = 6, 3
    vc = rng.normal(size=D)
    uo = rng.normal(size=D)
    un = rng.normal(size=(K, D))

    def loss(vc, uo, un):
        return -(np.log(sig(vc @ uo)) + np.log(sig(-(un @ vc))).sum())

    gp = sig(vc @ uo) - 1.0
    gn = sig(un @ vc)
    g_vc = gp * uo + gn @ un
    g_uo = gp * vc
    g_un = gn[:, None] * vc[None, :]

    eps = 1e-6
    def num(v):
        g = np.zeros_like(v)
        it = np.nditer(v, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index; old = v[idx]
            v[idx] = old + eps; lp = loss(vc, uo, un)
            v[idx] = old - eps; lm = loss(vc, uo, un)
            v[idx] = old; g[idx] = (lp - lm) / (2 * eps)
            it.iternext()
        return g

    say(f"L = -log s(v_c.u_o) - sum_k log s(-v_c.u_nk) = {loss(vc, uo, un):.4f}")
    for name, a, b in [("dL/dv_c", g_vc, num(vc)),
                       ("dL/du_o", g_uo, num(uo)),
                       ("dL/du_n", g_un, num(un))]:
        rel = np.abs(a - b).max() / np.abs(a).max()
        say(f"  {name:8s} 最大相对误差 {rel:.2e}")

# ----------------------------------------------------------------------
# 3) 本机真训：skip-gram + 负采样
# ----------------------------------------------------------------------
C  = ["france", "italy", "japan", "spain", "germany", "china"]
K_ = ["paris", "rome", "tokyo", "madrid", "berlin", "beijing"]
L_ = ["french", "italian", "japanese", "spanish", "german", "chinese"]
CAPCTX = ["mayor", "museum", "airport", "hotel", "bridge", "subway",
          "tourism", "harbor", "stadium", "cathedral"]
CTYCTX = ["nation", "government", "border", "population", "president",
          "treaty", "army", "embassy", "parliament", "republic"]
LNGCTX = ["grammar", "pronunciation", "dictionary", "poetry", "dialect",
          "literature", "accent", "syntax", "vocabulary", "alphabet"]

def build_corpus(reps=200, seed=11):
    rng = np.random.default_rng(seed)
    s = []
    for _ in range(reps):
        for i in range(6):
            s.append(f"{K_[i]} is the capital of {C[i]}".split())
            s.append(f"the capital of {C[i]} is {K_[i]}".split())
            s.append(f"the language of {C[i]} is {L_[i]}".split())
            s.append(f"people in {C[i]} speak {L_[i]}".split())
            for grp, ctx in [(K_[i], CAPCTX), (C[i], CTYCTX), (L_[i], LNGCTX)]:
                for _ in range(3):
                    a, b = rng.choice(10, 2, replace=False)
                    s.append(f"{grp} {ctx[a]} {ctx[b]}".split())
    rng.shuffle(s)
    return s

def train(sents, D=40, Cw=2, K=5, B=256, EP=20, LR=0.05, seed=7):
    vocab = sorted({w for s in sents for w in s})
    w2i = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    toks = [[w2i[w] for w in s] for s in sents]
    cnt = Counter(w for s in toks for w in s)
    p_neg = np.zeros(V)
    for w, c in cnt.items():
        p_neg[w] = c ** 0.75
    p_neg /= p_neg.sum()
    rng = np.random.default_rng(seed)
    Win = rng.uniform(-0.5 / D, 0.5 / D, size=(V, D))
    Wout = np.zeros((V, D))
    for ep in range(EP):
        cs, os_ = [], []
        for s in toks:
            n = len(s)
            for tt in range(n):
                r = rng.integers(1, Cw + 1)
                for j in range(1, r + 1):
                    if tt - j >= 0: cs.append(s[tt]); os_.append(s[tt - j])
                    if tt + j < n:  cs.append(s[tt]); os_.append(s[tt + j])
        cs, os_ = np.array(cs), np.array(os_)
        perm = rng.permutation(len(cs)); cs, os_ = cs[perm], os_[perm]
        lr = LR * (1 - ep / EP) + 1e-4
        for st in range(0, len(cs), B):
            c = cs[st:st + B]; o = os_[st:st + B]; b = len(c)
            neg = rng.choice(V, size=(b, K), p=p_neg)
            v = Win[c]; u = Wout[o]; un = Wout[neg]
            gp = sig((v * u).sum(1)) - 1.0
            gn = sig(np.einsum("bd,bkd->bk", v, un))
            np.add.at(Wout, o,  -lr * (gp[:, None] * v))
            np.add.at(Wout, neg, -lr * (gn[:, :, None] * v[:, None, :]))
            np.add.at(Win,  c,  -lr * (gp[:, None] * u +
                                       np.einsum("bk,bkd->bd", gn, un)))
    return vocab, w2i, Win

def part3():
    say()
    say("=" * 72)
    say("3) 本机真训 skip-gram + 负采样（numpy，无框架）")
    say("=" * 72)
    sents = build_corpus()
    n_tok = sum(len(s) for s in sents)
    vocab, w2i, Win = train(sents)
    E = Win / np.linalg.norm(Win, axis=1, keepdims=True)
    say(f"语料 {len(sents)} 句 / {n_tok} token / 词表 {len(vocab)}；D=40, C=2, k=5, "
        f"batch=256, epochs=20, lr=0.05；噪声分布 p ∝ count^0.75")
    say("（不开 t=1e-5 子采样：该阈值按 10^9 词量级标定，玩具语料上会把高频词全丢掉）")

    def nn(w, n=3):
        s = E @ E[w2i[w]]; s[w2i[w]] = -9
        idx = np.argsort(-s)[:n]
        return ", ".join(f"{vocab[i]:9s}{s[i]:.2f}" for i in idx)

    say("最近邻：")
    for w in ["paris", "france", "french"]:
        say(f"  {w:8s} -> {nn(w)}")

    cats = {}
    for grp in (C, K_, L_):
        for w in grp: cats[w] = id(grp)
    hit = 0
    for w in C + K_ + L_:
        s = E @ E[w2i[w]]; s[w2i[w]] = -9
        idx = np.argsort(-s)[:3]
        hit += all(cats[vocab[i]] == cats[w] for i in idx)
    say(f"同组纯度（18 个实体词，top-3 邻居全部同组）：{hit}/18")

    def acc(group):
        ok = 0; n = 0
        for i in range(6):
            for j in range(6):
                if i == j: continue
                x = Win[w2i[group[i]]] - Win[w2i[C[i]]] + Win[w2i[C[j]]]
                s = E @ (x / np.linalg.norm(x))
                for w in (group[i], C[i], C[j]): s[w2i[w]] = -9
                n += 1; ok += vocab[int(np.argmax(s))] == group[j]
        return ok, n
    a, an = acc(K_); b, bn = acc(L_)
    say(f"类比题 vec(b)-vec(a)+vec(c)，排除三个输入词取最近邻；随机基线 {100/(len(vocab)-3):.1f}%")
    say(f"  country->capital {a:2d}/{an:2d} = {100*a/an:.1f}%")
    say(f"  country->language {b:2d}/{bn:2d} = {100*b/bn:.1f}%")

    # 关系向量一致性：cos( v(cap_i)-v(country_i), v(cap_j)-v(country_j) )
    diffs = []
    for i in range(6):
        for j in range(i + 1, 6):
            d1 = Win[w2i[K_[i]]] - Win[w2i[C[i]]]
            d2 = Win[w2i[K_[j]]] - Win[w2i[C[j]]]
            diffs.append(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2)))
    rd = np.array(diffs)
    say(f"15 对 capital 关系向量的余弦：均值 {rd.mean():.2f}，最大 {rd.max():.2f}")

if __name__ == "__main__":
    part1(); part2(); part3()
