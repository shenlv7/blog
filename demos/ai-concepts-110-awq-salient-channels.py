#!/usr/bin/env python3
"""AWQ (activation-aware weight quantization) 的最小可复现实验。

合成一层线性层 y = W x，激活按通道重尾（模拟 LLM 里的 outlier channel），
权重做 group-wise 非对称 INT4 量化，比较三种方案对输出误差的影响：

  1) RTN        : 直接对 W 做 INT4（group=32）
  2) AWQ        : 等价缩放 W·diag(s)、x/diag(s)，s_j ∝ mean|x_j|^α，α 用校准集扫
  3) mixed-4/16 : 把 top-1% 的列留 fp16，其余 INT4（多花的那点 bit 不算在 4bit 里）

全部是本机 numpy 计算，不是 GPU 实测，也不涉及真实模型权重。
"""
import numpy as np

RNG = np.random.default_rng(0)
D_IN, D_OUT = 512, 256
GROUP = 32
QMAX = 15
N_CALIB, N_TEST = 256, 512
N_SALIENT_ACT = 3          # 3/512 ≈ 0.6% 通道有 12 倍的激活幅度
OUTLIER_GAIN = 12.0


def make_problem(gain=OUTLIER_GAIN, seed=0):
    rng = np.random.default_rng(seed)
    # 激活：每通道一个尺度，3 个通道重尾（LLM 里 0.1%~1% 通道幅度是其余的 10~100 倍）
    act_scale = np.exp(rng.normal(0, 0.25, D_IN))
    hot = rng.choice(D_IN, N_SALIENT_ACT, replace=False)
    act_scale[hot] *= gain
    # 权重：每列幅度大致齐平，但和激活幅度无关 —— 重尾通道对应的小权重正是被 4bit 碾碎的那批
    w_col = np.exp(rng.normal(0, 0.35, D_IN))
    W = rng.normal(0, 1, (D_OUT, D_IN)) / np.sqrt(D_IN) * w_col[None, :]
    x_calib = rng.normal(0, 1, (N_CALIB, D_IN)) * act_scale[None, :]
    x_test = rng.normal(0, 1, (N_TEST, D_IN)) * act_scale[None, :]
    return W, x_calib, x_test, hot


def int4_rtn(Wmat, group=GROUP):
    """按输入维分组、非对称 INT4 的 round-to-nearest 量化（返回反量化后的矩阵）。"""
    out = np.empty_like(Wmat)
    for g0 in range(0, Wmat.shape[1], group):
        blk = Wmat[:, g0:g0 + group]
        lo, hi = blk.min(axis=1, keepdims=True), blk.max(axis=1, keepdims=True)
        scale = np.maximum((hi - lo) / QMAX, 1e-12)
        zp = np.round(-lo / scale)
        q = np.clip(np.round(blk / scale) + zp, 0, QMAX)
        out[:, g0:g0 + group] = (q - zp) * scale
    return out


def rel_err(Wq, x, W, keep_bits_cols=None):
    if keep_bits_cols is not None:
        Wq = Wq.copy()
        Wq[:, keep_bits_cols] = W[:, keep_bits_cols]     # 这些列按 fp16 原样保留
    y, yq = x @ W.T, x @ Wq.T
    return float(((yq - y) ** 2).sum() / (y ** 2).sum()), float(
        np.mean(np.sum(yq * y, 1) / (np.linalg.norm(yq, axis=1) * np.linalg.norm(y, axis=1)))
    )


def awq(W, x_calib, alphas=(0, .1, .25, .4, .55, .7, .85, 1.0)):
    """扫 α，s_j ∝ mean|x_j|^α（归一化到几何均值 1）。返回最优 α 与量化矩阵。"""
    a_calib = np.abs(x_calib).mean(axis=0)
    best = None
    for a in alphas:
        s = (a_calib / a_calib.max()) ** a
        s = s / np.exp(np.log(s).mean())                 # 归一化，保持权重整体尺度
        Wq = int4_rtn(W * s[None, :]) / s[None, :]       # 量化后再折回来，等价于 quantize(W·s)·x/s
        e, _ = rel_err(Wq, x_calib, W)
        if best is None or e < best[1]:
            best = (a, e, Wq, s)
    return best


def main():
    print(f'层: {D_OUT}×{D_IN} = {D_OUT * D_IN} 权重, INT4 (16 个格点), group={GROUP}')
    print(f'重尾通道 {N_SALIENT_ACT}/{D_IN} = {N_SALIENT_ACT / D_IN:.2%} 的权重列\n')
    print(f'{"重尾倍数":<8}{"输出能量占比":>12}{"RTN MSE":>12}{"AWQ MSE":>12}'
          f'{"AWQ/RTN":>9}{"最优 α":>7}{"最大 s":>7}')
    for gain in (1.0, 6.0, 24.0, 96.0, 240.0):
        W, x_calib, x_test, hot = make_problem(gain)
        contrib = np.abs(x_test).mean(0) * np.abs(W).mean(0)
        share = contrib[hot].sum() / contrib.sum()
        e_rtn, _ = rel_err(int4_rtn(W), x_test, W)
        a_best, _, W_awq, s = awq(W, x_calib)
        e_awq, _ = rel_err(W_awq, x_test, W)
        print(f'{gain:<8.0f}{share:>11.1%}{e_rtn:>12.3e}{e_awq:>12.3e}'
              f'{e_awq / e_rtn:>8.2f}x{a_best:>7}{s.max():>6.1f}x')

    # 主实验取 96 倍：三个通道吃掉约三成输出能量，接近「少数通道主导」的真实形态
    W, x_calib, x_test, hot = make_problem(96.0)
    contrib = np.abs(x_test).mean(0) * np.abs(W).mean(0)
    share = contrib[hot].sum() / contrib.sum()

    e_rtn, c_rtn = rel_err(int4_rtn(W), x_test, W)

    a_best, e_cal, W_awq, s = awq(W, x_calib)
    e_awq, c_awq = rel_err(W_awq, x_test, W)

    # 对照组：同样的缩放幅度分布，但打乱「谁该被放大」—— 验证收益来自排序，不是随便缩放
    rng = np.random.default_rng(7)
    s_rand = np.exp(rng.normal(0, np.log(s).std(), D_IN))
    s_rand /= np.exp(np.log(s_rand).mean())
    W_rand = int4_rtn(W * s_rand[None, :]) / s_rand[None, :]
    e_rand, c_rand = rel_err(W_rand, x_test, W)

    # 少 bit 的替代方案：1% 权重列留 fp16，其余照旧 INT4
    keep = np.argsort(-contrib)[:int(0.01 * D_IN)]
    e_mix, c_mix = rel_err(int4_rtn(W), x_test, W, keep)
    e_hot, c_hot = rel_err(int4_rtn(W), x_test, W, hot)

    print(f'\n主实验: 重尾 {96:.0f}×，三通道占输出能量 {share:.1%}')
    print(f'{"方案":<24}{"输出相对 MSE":>14}{"cos":>9}{"相对 RTN":>10}')
    rows = [('RTN INT4 (g=32)', e_rtn, c_rtn), ('随机缩放 INT4', e_rand, c_rand),
            (f'AWQ INT4 (α={a_best})', e_awq, c_awq), ('RTN + 1% 列 fp16', e_mix, c_mix),
            ('RTN + 重尾通道 fp16', e_hot, c_hot)]
    for name, e, c in rows:
        print(f'{name:<24}{e:>14.3e}{c:>9.4f}{e / e_rtn:>10.2f}x')

    top_s = np.argsort(-s)[:6]
    print(f'\nAWQ: 校准集最优 α={a_best} (MSE {e_cal:.3e})，s 范围 '
          f'{s.min():.2f}~{s.max():.1f}×，中位 {np.median(s):.2f}×')
    print(f's 最大的 6 个通道 {top_s.tolist()}，命中重尾通道 {len(set(top_s) & set(hot))} 个')

    # α 扫描：0 = 退化成 RTN，1 = 完全按激活幅度放大
    a_act = np.abs(x_calib).mean(axis=0)
    print('\nα 扫描（校准集 / 测试集 输出 MSE）:')
    for a in (0, .1, .25, .4, .55, .7, .85, 1.0):
        s_a = (a_act / a_act.max()) ** a
        s_a = s_a / np.exp(np.log(s_a).mean())
        Wq = int4_rtn(W * s_a[None, :]) / s_a[None, :]
        e_ca, _ = rel_err(Wq, x_calib, W)
        e_te, _ = rel_err(Wq, x_test, W)
        print(f'  α={a:<4} calib {e_ca:.3e}  test {e_te:.3e}  最重通道误差 '
              f'{np.linalg.norm(Wq[:, hot[0]] - W[:, hot[0]]) / np.linalg.norm(W[:, hot[0]]):.4f}')

    # 每个重尾通道自己的权重量化误差
    for j in hot:
        q = int4_rtn(W)[:, j]
        print(f'  通道 {j:>3}: 权重相对误差 {np.linalg.norm(q - W[:, j]) / np.linalg.norm(W[:, j]):.4f} '
              f'-> {np.linalg.norm(W_awq[:, j] - W[:, j]) / np.linalg.norm(W[:, j]):.4f} (AWQ)')

    n = W.size
    print(f'\n存储: fp16 {n * 2 / 1024:.0f} KB -> INT4+g32 {n * 0.5 / 1024:.0f} KB'
          f' + 缩放 {D_OUT * (D_IN // GROUP) * 4 / 1024:.0f} KB = '
          f'{n * 0.5 / 1024 + D_OUT * (D_IN // GROUP) * 4 / 1024:.0f} KB')


if __name__ == '__main__':
    main()
