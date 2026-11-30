"""机制可控脉搏波基准（Stage 1）：生成器、φ、四类机制族、精确 Shapley 真值。

设计要点
--------
1. 标签不是"随便设一个函数"，而是 y = g(φ(x))：φ 是从波形到 3 个可解释参数的
   提取（反射波比 r、反射时延 d、前波宽度 w），g 是已知的机制函数。
   因此对**任意**波形（包括拼接出来的混合波形）y 都有定义，精确 Shapley 可算。
2. 干扰参数 off（整体时移）改变像素但 φ 对其不变。任何把归因放到边界区的
   方法都会在这里被记假阳性——这正是现有归因评测最缺的一项。
3. 四类机制族刻意包含：可加单调、交互、非单调（倒 U）、符号反转。
   若只用单调机制，连设定错误的线性模型也能拿到 r>0.8（冒烟实测），基准没有分辨力。

形态约束（保证 φ 可逆，改动前先读）
----------------------------------
前波用"高斯上升沿 + 指数下降沿"，下降沿常数 0.35w（快速 runoff）。反射波用
更窄的高斯（0.9w）。若反射波宽度 ≥1.2w 或时延 <2.6w，反射峰会淹没在前波尾迹里，
φ 的 d 会锁死在搜索窗口起点（已实测：C1 相对误差 0.73）。因此采样时**联合约束
d ≥ 2.6w**，这是生成器的硬约束，不是可调参数。

关节约定
--------
* 波形 256 点，逐周期 min-max 到 [0,1]（与真实数据 UNCAL 协议一致）。
* 区段级归因：8 个等长窗口，每窗 32 点；联盟数 2^8 = 256，精确可枚举。
* Shapley 基线：背景样本（默认 32 条）的期望，v(S) 在背景上取期望。

自检（不通过不许进 Stage 2）
--------------------------
C1 φ 可逆性：r/d 中位相对误差 < 5%，w < 10%
C2 效率性：Σ_i φ_i == v(N) − v(∅)，相对误差 < 1e-8（特征级与区段级都查）
C3 形态合法性：反射峰可检测占比 > 95%

用法
----
python bench/gen.py --selfcheck
"""
import argparse
import itertools
import math
import os
import time

import numpy as np

T = np.linspace(0.0, 1.0, 256)
L = len(T)
N_WIN = 8
WIN = L // N_WIN

PARAMS = ("r", "d", "w", "off")
CAUSAL = ("r", "d", "w")
# z 的标准化常数：生成区间中点为原点、半宽为尺度
CENTER = np.array([0.525, 0.2425, 0.060])
SCALE = np.array([0.225, 0.1075, 0.015])

FRONT_C, RUNAWAY, REFL_W = 0.22, 0.35, 0.90
D_MIN_RATIO = 2.6

FAMILIES = ("M1_additive", "M2_interaction", "M3_nonmonotone", "M4_signflip")

FAMILY_NOTE = {
    "M1_additive": "三项可加、全部单调：线性方法应当已经不错",
    "M2_interaction": "加入 r×d 交互：可加模型会漏掉，加性解释必然不完整",
    "M3_nonmonotone": "w 的影响是倒 U（最优宽度）：单调方法方向会错",
    "M4_signflip": "r 的效应符号由 d 决定：任何全局符号的归因都会在半个样本上反号",
}


# ------------------------------------------------------------------ 生成器
def sample_params(n, seed=0, with_off=True):
    rs = np.random.RandomState(seed)
    r = rs.uniform(0.15, 0.90, n)
    w = rs.uniform(0.045, 0.075, n)
    lo = np.maximum(D_MIN_RATIO * w, 0.13)
    d = lo + rs.uniform(0.0, 1.0, n) * (0.35 - lo)
    off = rs.uniform(-0.02, 0.02, n) if with_off else np.zeros(n)
    return np.column_stack([r, d, w, off])


def _kernel(t, c, w):
    """不对称核：c 之前为高斯上升沿，之后按 0.35w 指数下降。"""
    dt = t - c
    up = np.exp(-0.5 * (dt / w) ** 2)
    dn = np.exp(-dt / (RUNAWAY * w))
    return np.where(dt <= 0, up, dn)


def wave(P):
    """参数 -> 256 点波形（min-max 归一化）。P: (n,4) [r,d,w,off]"""
    P = np.atleast_2d(np.asarray(P, float))
    r, d, w, off = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    t = T[None, :] - off[:, None]
    fwd = _kernel(t, FRONT_C, w[:, None])
    ref = _kernel(t, FRONT_C + d[:, None], REFL_W * w[:, None])
    x = np.clip(fwd + r[:, None] * ref, 0.0, None)
    mn = x.min(1, keepdims=True)
    mx = x.max(1, keepdims=True)
    return (x - mn) / (mx - mn + 1e-12)


def phi(X):
    """波形 -> (r_hat, d_hat, w_hat)。对整体时移不变，因此不受 off 影响。"""
    X = np.atleast_2d(np.asarray(X, float))
    n = X.shape[0]
    idx = np.arange(n)
    t1 = X.argmax(1)
    p1 = X[idx, t1]
    above = X > (0.5 * p1)[:, None]
    first = above.argmax(1)                      # 上升沿半高点
    w_hat = (t1 - first) / (1.1774 * (L - 1))    # 高斯上升沿：t1-t_half = 1.1774w
    lo = np.minimum(t1 + int(0.055 * (L - 1)), L - 2)
    ti = np.arange(L)[None, :]
    Xm = np.where(ti >= lo[:, None], X, -1e9)
    t2 = Xm.argmax(1)
    p2 = X[idx, t2]
    r_hat = np.clip(p2 / np.maximum(p1, 1e-12), 0.0, 1.5)
    d_hat = np.clip((t2 - t1) / (L - 1), 1e-4, None)
    return np.column_stack([r_hat, d_hat, w_hat])


# ------------------------------------------------------------------ 机制族
def zscore(P3):
    return (np.atleast_2d(P3)[:, :3] - CENTER) / SCALE


def g_from_z(z, family):
    z = np.atleast_2d(z)
    zr, zd, zw = z[:, 0], z[:, 1], z[:, 2]
    if family == "M1_additive":
        y = 0.80 * np.tanh(1.2 * zr) + 0.60 * zd + 0.45 * zw
    elif family == "M2_interaction":
        y = 0.80 * np.tanh(1.2 * zr) + 0.60 * zd + 0.45 * zw + 0.70 * zr * zd
    elif family == "M3_nonmonotone":
        y = 0.80 * np.tanh(1.2 * zr) + 0.60 * zd + 1.20 * (1.0 - 0.5 * zw ** 2)
    elif family == "M4_signflip":
        y = 0.80 * np.tanh(1.2 * zr) * np.sign(zd) + 0.60 * zd + 0.45 * zw
    else:
        raise ValueError(family)
    return y


def label(X, family):
    return g_from_z(zscore(phi(X)), family)


# ------------------------------------------------------------------ 精确 Shapley
def _weights(M):
    return np.array([math.factorial(s) * math.factorial(M - s - 1) / math.factorial(M)
                     for s in range(M)])


def shapley_features(X_batch, X_bg, family):
    """特征级精确 Shapley（3 个因果特征，8 个联盟）。"""
    zx = zscore(phi(X_batch))
    z0 = zscore(phi(X_bg)).mean(0, keepdims=True)
    M = 3
    out = np.zeros((len(zx), M))
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for k in range(M):
            for S in itertools.combinations(others, k):
                w = (math.factorial(len(S)) * math.factorial(M - len(S) - 1)
                     / math.factorial(M))
                za = np.tile(z0, (len(zx), 1))       # v(S∪i)：S 与 i 都取 x
                if S:
                    za[:, list(S)] = zx[:, list(S)]
                za[:, i] = zx[:, i]
                zb = np.tile(z0, (len(zx), 1))       # v(S)：仅 S 取 x，i 留基线
                if S:
                    zb[:, list(S)] = zx[:, list(S)]
                out[:, i] += w * (g_from_z(za, family) - g_from_z(zb, family))
    return out


def shapley_regions(X_batch, X_bg, family, n_bg=32, seed=0, n_win=N_WIN):
    """区段级精确 Shapley（8 窗口，256 联盟，背景期望精确枚举）。"""
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(X_bg))
    bg = X_bg[rs.choice(len(X_bg), nb, replace=False)]
    n = len(X_batch)
    M = n_win
    wts = _weights(M)

    tiles = np.tile(X_batch, (nb, 1))
    v = np.zeros((2 ** M, n))
    for S in range(2 ** M):
        H = tiles.copy()
        for w_ in range(M):
            if not (S >> w_) & 1:
                H[:, w_ * WIN:(w_ + 1) * WIN] = np.repeat(
                    bg[:, w_ * WIN:(w_ + 1) * WIN], n, axis=0)
        v[S] = g_from_z(zscore(phi(H)), family).reshape(nb, n).mean(0)

    out = np.zeros((n, M))
    full = np.arange(2 ** M)
    for i in range(M):
        bit = 1 << i
        Sw = full[(full & bit) == 0]
        s = np.array([bin(t).count("1") for t in Sw])
        out[:, i] = ((v[Sw | bit] - v[Sw]) * wts[s][:, None]).sum(0)
    return out, v[2 ** M - 1], v[0]


# ------------------------------------------------------------------ 自检
def selfcheck(n=2000, seed=0):
    print("=== C1 φ 可逆性 ===", flush=True)
    P = sample_params(n, seed)
    X = wave(P)
    Ph = phi(X)
    ok = True
    for j, nm in enumerate(CAUSAL):
        rel = np.abs(Ph[:, j] - P[:, j]) / np.maximum(np.abs(P[:, j]), 1e-9)
        med = float(np.median(rel))
        tol = 0.05 if nm in ("r", "d") else 0.10
        good = med < tol
        ok &= good
        print(f"  {nm}: 中位相对误差 {med:.4f} (容差 {tol}) "
              f"{'PASS' if good else 'FAIL'}", flush=True)

    print("=== C2 效率性（特征级与区段级）===", flush=True)
    Xb = X[:128]
    Xbg = X[128:160]
    for fam in FAMILIES:
        sf = shapley_features(Xb, Xbg, fam)
        z0 = zscore(phi(Xbg)).mean(0, keepdims=True)
        tgt_f = (g_from_z(zscore(phi(Xb)), fam)
                 - g_from_z(np.tile(z0, (len(Xb), 1)), fam))
        e1 = float(np.abs(sf.sum(1) - tgt_f).max() / (np.abs(tgt_f).std() + 1e-12))
        sr, vN, v0 = shapley_regions(Xb[:32], Xbg, fam, n_bg=16, seed=seed)
        tgt_r = vN - v0
        e2 = float(np.abs(sr.sum(1) - tgt_r).max() / (np.abs(tgt_r).std() + 1e-12))
        good = e1 < 1e-8 and e2 < 1e-8
        ok &= good
        print(f"  {fam:<16s} 特征级 rel={e1:.2e} 区段级 rel={e2:.2e} "
              f"{'PASS' if good else 'FAIL'}", flush=True)

    print("=== C3 形态合法性 ===", flush=True)
    ti = np.arange(L)[None, :]
    t1 = X.argmax(1)
    lo = np.minimum(t1 + int(0.055 * (L - 1)), L - 2)
    Xm = np.where(ti >= lo[:, None], X, -1e9)
    t2 = Xm.argmax(1)
    p2 = X[np.arange(n), t2]
    det = ((p2 > 0.12) & ((t2 - t1) > int(0.06 * (L - 1)))).mean()
    good = det > 0.95
    ok &= good
    print(f"  反射峰可检测占比 {det:.3f} {'PASS' if good else 'FAIL'}", flush=True)

    print("=== 参数区间与真实数据的可比性 ===", flush=True)
    try:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "scripts"))
        import probe_what as PW
        for src in ("rad", "car"):
            Xr, _ = PW.load(src)
            Pr = phi(Xr)
            print(f"  {src}: r[{np.percentile(Pr[:,0],5):.2f},"
                  f"{np.percentile(Pr[:,0],95):.2f}] "
                  f"d[{np.percentile(Pr[:,1],5):.3f},"
                  f"{np.percentile(Pr[:,1],95):.3f}] "
                  f"w[{np.percentile(Pr[:,2],5):.3f},"
                  f"{np.percentile(Pr[:,2],95):.3f}]", flush=True)
    except Exception as e:                                   # noqa: BLE001
        print(f"  真实数据对照跳过：{e}", flush=True)

    print(f"\n总判定：{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    if a.selfcheck:
        t0 = time.time()
        selfcheck(a.n)
        print(f"耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
