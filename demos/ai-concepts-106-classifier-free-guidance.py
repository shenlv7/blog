"""
CFG（classifier-free guidance）对终止分布的作用 —— 解析模拟，不是扩散模型实测。

CFG 把条件得分和无条件得分组合成
    s_w(x) = (1+w) s_c(x) − w s_u(x)
对应的分布是 q_w ∝ p_c^(1+w) · p_u^(-w)。注意它不是把 p_c 调得更「浓」：
w≠0 时目标分布本身已经换了。

实验 A：两个高斯模式（-2 / +2，σ=0.8），无条件 50/50，条件 20/80。
        测「引导选出模式后，继续加 w 还有没有收益」。
实验 B：宽无条件 N(0,3²) vs 窄条件 N(2,0.6²)。
        测「条件比无条件窄时，分布怎么变」。
实验 C：等方差 N(0,3²) vs N(2,3²)，得分差是常数。
        测「得分差被线性放大后，样本会不会离开数据支撑」。
三个实验都在网格上精确算出 q_w 再逆 CDF 采样，不含神经网络与调度器。
"""
import numpy as np

GRID = np.linspace(-80, 80, 160001)


def log_gauss(x, mu, sigma):
    return -0.5 * ((x - mu) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))


def log_mix(x, means, sigma, weights):
    comp = np.log(weights)[None, :] + log_gauss(x[:, None], means[None, :], sigma)
    m = comp.max(axis=1, keepdims=True)
    return m[:, 0] + np.log(np.exp(comp - m).sum(axis=1))


def guided(log_pc, log_pu, w):
    lq = (1.0 + w) * log_pc - w * log_pu
    lq -= lq.max()
    q = np.exp(lq)
    return q / np.trapezoid(q, GRID)


def sample(q, n=200_000, seed=0):
    cdf = np.concatenate([[0.0], np.cumsum((q[1:] + q[:-1]) * 0.5 * np.diff(GRID))])
    cdf /= cdf[-1]
    return np.interp(np.random.default_rng(seed).random(n), cdf, GRID)


print("实验 A：两模式混合（无条件 50/50，条件 20/80，σ=0.8）")
mu = np.array([-2.0, 2.0])
lp_u = log_mix(GRID, mu, 0.8, [0.5, 0.5])
lp_c = log_mix(GRID, mu, 0.8, [0.2, 0.8])
q_c = guided(lp_c, lp_u, 0.0)
print(f"{'w':>4} {'均值':>7} {'标准差':>7} {'左模式%':>8} {'总计变差':>8}")
for w in [0, 1, 2, 3, 5, 7, 10, 15]:
    q = guided(lp_c, lp_u, w)
    s = sample(q)
    tv = 0.5 * np.trapezoid(np.abs(q - q_c), GRID)
    print(f"{w:>4} {s.mean():>7.2f} {s.std():>7.2f} {100*(s < 0).mean():>8.2f} {tv:>8.3f}")

print("\n实验 B：宽无条件 N(0,3²) vs 窄条件 N(2,0.6²)")
lp_u2 = log_gauss(GRID, 0.0, 3.0)
lp_c2 = log_gauss(GRID, 2.0, 0.6)
print(f"{'w':>4} {'均值':>7} {'标准差':>7} {'解析 σ':>8}")
for w in [0, 1, 3, 5, 7, 10, 15]:
    s = sample(guided(lp_c2, lp_u2, w), seed=1)
    var = 1.0 / ((1 + w) / 0.6**2 - w / 3.0**2)
    print(f"{w:>4} {s.mean():>7.2f} {s.std():>7.2f} {np.sqrt(var):>8.3f}")

print("\n实验 C：等方差 N(0,3²) vs N(2,3²)，得分差恒为 2/9")
lp_u3 = log_gauss(GRID, 0.0, 3.0)
lp_c3 = log_gauss(GRID, 2.0, 3.0)
print(f"{'w':>4} {'均值':>7} {'标准差':>7} {'x>11 %':>8} {'公式均值':>9}")
for w in [0, 1, 3, 5, 7, 10, 15]:
    s = sample(guided(lp_c3, lp_u3, w), seed=2)
    print(f"{w:>4} {s.mean():>7.2f} {s.std():>7.2f} {100*(s > 11).mean():>8.2f} {2.0 + 2.0*w:>9.2f}")
