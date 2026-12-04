"""102 — 解释忠实性：归因分数 vs 因果影响（纯 numpy，本机可跑）

玩具设定：一个线性分类器，3 个特征
  x1 真实证据（与隐变量 u 同向）
  x2 捷径特征（训练集里与 u 高度相关，OOD 时符号翻转）
  x3 纯噪声
比较三种「这个特征重不重要」的说法：
  1) gradient x input（归因分数）
  2) occlusion（把特征置 0，看 logit 变化 = 删除检验）
  3) retrain-without（把这列特征从数据和模型里都删掉再训练 = ROAR）
"""
import numpy as np

rng = np.random.default_rng(7)


def make(n, flip_shortcut=False, seed=0):
    r = np.random.default_rng(seed)
    u = r.normal(0, 1, n)
    x1 = u + 0.60 * r.normal(0, 1, n)
    x2 = 0.80 * u + 0.60 * r.normal(0, 1, n)
    if flip_shortcut:
        x2 = -x2                # OOD：边缘分布不变，只把相关性翻成 -0.69
    x3 = r.normal(0, 1, n)      # 噪声
    y = (u > 0).astype(int)
    flip = r.random(n) < 0.08   # 8% 标签噪声
    y = np.where(flip, 1 - y, y)
    return np.c_[x1, x2, x3], y


Xtr, ytr = make(4000, seed=1)
Xi, yi = make(2000, seed=2)
Xo, yo = make(2000, flip_shortcut=True, seed=3)   # 捷径符号翻转的世界


def train(X, y, iters=3000, lr=0.5):
    w = np.zeros(X.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / n + 1e-4 * w)
        b -= lr * g.mean()
    return w, b


def acc(X, y, w, b):
    return ((X @ w + b > 0).astype(int) == y).mean()


w, b = train(Xtr, ytr)
print(f"corr(x1,x2) on train = {np.corrcoef(Xtr[:, 0], Xtr[:, 1])[0, 1]:.3f}")
print(f"weights  = {np.round(w, 3)}  bias={b:+.3f}")
print(f"acc  iid = {acc(Xi, yi, w, b):.3f}   acc OOD = {acc(Xo, yo, w, b):.3f}")

# ---- 1) gradient x input：每个特征的平均 |归因|
gxi = np.abs(Xi * w).mean(0)
gxi_share = gxi / gxi.sum()
print("\n[grad×input] mean|attr| =", np.round(gxi, 3), " share =", np.round(gxi_share, 3))

# ---- 2) occlusion：把单个特征置 0，看 logit 与预测的变化
def occlude(X, w, b, i):
    X2 = X.copy()
    X2[:, i] = 0.0
    d = (X2 @ w + b) - (X @ w + b)
    flip = ((X2 @ w + b > 0) != (X @ w + b > 0)).mean()
    return d, flip


print("\n[occlusion] 每列置 0：平均绝对 logit 变化 / 预测翻转率")
occ = {}
for i in range(3):
    di, fi = occlude(Xi, w, b, i)
    do, fo = occlude(Xo, w, b, i)
    occ[i] = (np.abs(di).mean(), fi, np.abs(do).mean(), fo)
    print(f"  x{i+1}: iid |Δ| {np.abs(di).mean():.3f} flip {fi:.1%}   "
          f"OOD |Δ| {np.abs(do).mean():.3f} flip {fo:.1%}")

# ---- 3) retrain-without（ROAR）：删掉这列特征重新训练
print("\n[retrain w/o feature] 去掉一列后重新训练，看 iid / OOD 准确率")
base_i, base_o = acc(Xi, yi, w, b), acc(Xo, yo, w, b)
for i in range(3):
    keep = [j for j in range(3) if j != i]
    wi, bi = train(Xtr[:, keep], ytr)
    ai, ao = acc(Xi[:, keep], yi, wi, bi), acc(Xo[:, keep], yo, wi, bi)
    print(f"  drop x{i+1}: iid {ai:.3f} ({ai-base_i:+.3f})   OOD {ao:.3f} ({ao-base_o:+.3f})   w={np.round(wi,3)}")

# ---- 4) 同一列特征 x2 的三种说法
print("\n[summary] x2（捷径列）的三种说法")
print(f"  grad×input share : {gxi_share[1]:.1%}   (排第 {int(np.argsort(-gxi_share).tolist().index(1))+1})")
print(f"  occlusion iid    : |Δlogit| {occ[1][0]:.3f} flip {occ[1][1]:.1%}  → 看起来只是个次要特征")
print(f"  occlusion OOD    : |Δlogit| {occ[1][2]:.3f} flip {occ[1][3]:.1%}")
print(f"  occlusion x1 iid : flip {occ[0][1]:.1%}  (真证据的翻转率反而更低)")
