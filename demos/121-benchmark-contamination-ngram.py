#!/usr/bin/env python3
"""121 · 基准污染检测：n-gram 重叠到底能抓到什么

纯 Python 合成文本实验（不是真实 LLM 实测，也不调用任何 API）。
问的问题：把 benchmark 题目按不同比例改写，n-gram 重叠检测的召回怎么掉；
以及「任意一个 n-gram 命中就报警」这种宽松阈值会被公共模板打成什么样。
"""
import hashlib
import random
import statistics

rng = random.Random(20261223)

# ---------- 合成词表 ----------
SYL = ["pre", "cal", "tor", "net", "ly", "di", "ver", "sen", "mor", "tun", "gri", "bal",
       "ket", "no", "ri", "stal", "ven", "qua", "lom", "ter", "sip", "han", "dro", "mel",
       "ur", "bas", "kin", "pol", "fen", "gar", "hul", "rin"]
WORDS = list({rng.choice(SYL) + rng.choice(SYL) for _ in range(400)})[:300]
FUNC = ["the", "of", "and", "in", "to", "a", "is", "that", "for", "with",
        "on", "by", "as", "be", "it", "this", "from", "at", "are", "an"]


def stream(n):
    """一段 n 个 token 的合成正文（40% 虚词）。"""
    return [rng.choice(FUNC) if rng.random() < 0.4 else rng.choice(WORDS) for _ in range(n)]


# 考试网站上反复出现的那句说明 —— 真实抓取语料里会有
BOILER = ("instructions read each question carefully and choose the single best answer "
          "from the options given below").split()      # 17 token

PREFIX = "which of the following statements best describes".split()  # 7 token

N_ITEMS = 240
ITEMS = [PREFIX + stream(45) for _ in range(N_ITEMS)]


def edit(toks, p, rng):
    """每 token 以概率 p 被换掉（随机词，≠ 原词），模拟改写/翻译/改数字。"""
    out = []
    for t in toks:
        if rng.random() < p:
            w = rng.choice(WORDS)
            while w == t:
                w = rng.choice(WORDS)
            out.append(w)
        else:
            out.append(t)
    return out


def grams(toks, n):
    return [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def h(s):
    return hashlib.blake2b(s.encode(), digest_size=8).digest()


def build_corpus(n_docs, p_items):
    """返回 docs；p_items 是 {item_idx: 每 token 改写概率}。"""
    docs = []
    for _ in range(n_docs):
        if rng.random() < 0.15:                       # 15% 的页面带考试说明
            docs.append(BOILER + stream(60))
        else:
            docs.append(stream(80))
    for idx, p in p_items.items():
        body = ITEMS[idx] if p == 0 else edit(ITEMS[idx], p, rng)
        docs.append(body + stream(10))                # 被照抄进网页，后面接点别的
    return docs


def index_df(docs, n):
    """n-gram → 出现在多少个文档里（文档频次，用来做模板过滤）。"""
    df = {}
    for d in docs:
        seen = set(h(g) for g in grams(d, n))
        for k in seen:
            df[k] = df.get(k, 0) + 1
    return df


def score(item, n, df, max_df=10 ** 9):
    gs = [h(g) for g in grams(item, n)]
    if not gs:
        return 0.0, 0
    hit = [k for k in gs if 0 < df.get(k, 0) <= max_df]
    return len(hit) / len(gs), len(hit)


def report(df, n, items, label, max_df=10 ** 9, thresholds=(0.0, 0.1, 0.5, 0.9)):
    scores = [score(it, n, df, max_df)[0] for it in items]
    line = f"{label:26s} n={n:2d} max_df={max_df:<5} 均值={statistics.mean(scores):.3f}"
    det = [sum(1 for s in scores if s > t) / len(scores) for t in thresholds]
    line += "  报警率(>0/>0.1/>0.5/>0.9)=" + "/".join(f"{d:.2f}" for d in det)
    print(line)
    return scores


print("=" * 100)
print("A. 逐字照抄：13-gram 是 1.000")
docs = build_corpus(4000, {i: 0 for i in range(60)})       # 前 60 题被逐字抄进语料
df13 = index_df(docs, 13)
print(f"语料 {len(docs)} 篇；索引 {len(df13)} 个不同 13-gram")
leaked = report(df13, 13, ITEMS[:60], "逐字泄漏(60题)")
clean = report(df13, 13, ITEMS[60:], "干净题(180题)")
print(f"逐字泄漏分数 min={min(leaked):.3f}；干净题 max={max(clean):.3f}")

print("=" * 100)
print("B. 改写比例 p 扫描：存活分数 vs 理论值 (1-p)^13")
print(f"{'p':>5} | {'实测存活':>8} | {'(1-p)^13':>8} | 召回@>0.5 | 召回@>0.1 | 召回@>0")
for p in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]:
    setp = {i: p for i in range(60)}
    d = build_corpus(4000, setp)
    dfi = index_df(d, 13)
    s = [score(it, 13, dfi)[0] for it in ITEMS[:60]]
    rec = [sum(1 for x in s if x > t) / len(s) for t in (0.5, 0.1, 0.0)]
    print(f"{p:5.2f} | {statistics.mean(s):8.3f} | {(1-p)**13:8.3f} | "
          f"{rec[0]:9.2f} | {rec[1]:9.2f} | {rec[2]:6.2f}")

print("=" * 100)
print("C. 窗口长度的两难：短窗口抗改写，但撞模板")
print("   （同一份语料：60 题以 p=0.15 改写后泄漏；600 篇页面带考试说明模板）")
d = build_corpus(4200, {i: 0.15 for i in range(60)})
for n in [3, 5, 8, 13, 25]:
    dfn = index_df(d, n)
    sl = [score(it, n, dfn)[0] for it in ITEMS[:60]]
    sc = [score(it, n, dfn)[0] for it in ITEMS[60:]]
    print(f"{n:2d}-gram | 改写题均值 {statistics.mean(sl):.3f}  干净题均值 {statistics.mean(sc):.3f}  "
          f"干净题报警率(>0) {sum(1 for x in sc if x>0)/len(sc):.2f}  "
          f"干净题报警率(>0.5) {sum(1 for x in sc if x>0.5)/len(sc):.2f}")

print("=" * 100)
print("D. 文档频次过滤（df≤3 才算证据）把模板命中去掉")
for n in [5, 13]:
    dfn = index_df(d, n)
    sl = [score(it, n, dfn, 3)[0] for it in ITEMS[:60]]
    sc = [score(it, n, dfn, 3)[0] for it in ITEMS[60:]]
    dhits_l = [score(it, n, dfn, 3)[1] for it in ITEMS[:60]]
    print(f"{n:2d}-gram df≤3 | 改写题均值 {statistics.mean(sl):.3f} 干净题均值 {statistics.mean(sc):.3f} "
          f"干净题最大 {max(sc):.3f} 改写题命中数中位 {statistics.median(dhits_l):.0f}/{len(grams(ITEMS[0], n))}")

print("=" * 100)
print("E. 题面长短：同样的 p=0.15，短题更抓不到")
for L in [12, 20, 30, 45]:
    its = [PREFIX + stream(L) for _ in range(60)]
    # 重新生成语料，用这批短题替换 ITEMS[:60]
    save = ITEMS[:60]
    ITEMS[:60] = its
    dd = build_corpus(4200, {i: 0.15 for i in range(60)})
    ITEMS[:60] = save
    dfi = index_df(dd, 13)
    s = [score(it, 13, dfi)[0] for it in its]
    n_g = len(grams(its[0], 13))
    print(f"题长 {len(its[0]):3d} token（{n_g:3d} 个 13-gram）| p=0.15 存活均值 {statistics.mean(s):.3f} "
          f"召回@>0 {sum(1 for x in s if x>0)/len(s):.2f}")
