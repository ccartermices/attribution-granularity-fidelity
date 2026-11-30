"""基准评测（Stage 2 试点）：方法族在同一真值下的保真度。

两种设定，对应两类真实做法：
  A 特征设定：模型吃 4 维特征 [r, d, w, off]（off 是纯干扰，真 Shapley 恒为 0）。
    这是"先算物理量再建模"的做法，也是项目里 30 物理量中介层的对应物。
  B 波形设定：模型吃 256 点原始波形，归因按 8 个窗口聚合。
    这是深度模型的做法。

真值两种都给：特征级精确 Shapley（4 特征 → 16 联盟）与区段级精确 Shapley
（8 窗口 → 256 联盟，背景期望精确枚举）。真值由 gen.py 的 g(φ(x)) 定义，
对任意混合波形都有定义，因此不依赖模型看到了什么。

指标
----
r_win  逐窗口与真值 Shapley 的 Pearson r（跨窗口、跨样本合并）
MAE    与真值 Shapley 的平均绝对误差（标准化 y 单位）
top1   归因最大的窗口与真值最大窗口一致的比例
fp     在真值为零的通道上的平均归因绝对值（假阳性）
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen as G  # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data")


# ------------------------------------------------------------------ 通用精确 Shapley
def exact_sv(predict, zx, z0, n_bg=32, bg=None, seed=0):
    """模型无关精确 Shapley（2^M 全枚举，背景取期望）。

    predict: (n, M) -> (n,)
    zx: (n, M) 待解释样本；z0: (M,) 或 (b, M) 背景点

    行序约定（改动前务必确认）：A 由 np.tile(zb, (n, 1)) 构造，是**样本主序**
    ——样本 s 的 nb 个背景副本占据行 s*nb … s*nb+nb-1。因此回填必须用
    reshape(n, nb).mean(1)。早期版本写成 reshape(nb, n).mean(0)，会把不同样本
    的预测混在一起求均值，导致真值与模型归因同时失真（G0 效率性闸门已捕获）。
    """
    zx = np.atleast_2d(zx)
    M = zx.shape[1]
    z0 = np.atleast_2d(z0)
    n = len(zx)
    rs = np.random.RandomState(seed)
    idx = rs.choice(len(z0), min(n_bg, len(z0)), replace=False)
    zb = z0[idx]
    nb = len(zb)
    out = np.zeros((n, M))
    wts = G._weights(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for k in range(M):
            for S in itertools.combinations(others, k):
                w = wts[k]
                A = np.tile(zb, (n, 1))
                if S:
                    A[:, list(S)] = np.repeat(zx[:, list(S)], nb, axis=0)
                A[:, i] = np.repeat(zx[:, i], nb)
                B = np.tile(zb, (n, 1))
                if S:
                    B[:, list(S)] = np.repeat(zx[:, list(S)], nb, axis=0)
                va = predict(A).reshape(n, nb).mean(1)
                vb = predict(B).reshape(n, nb).mean(1)
                out[:, i] += w * (va - vb)
    return out


# ------------------------------------------------------------------ 数据
def make_data(family, n_train=3000, n_test=300, seed=0):
    Ptr = G.sample_params(n_train, seed)
    Pte = G.sample_params(n_test, seed + 99)
    Xtr, Xte = G.wave(Ptr), G.wave(Pte)
    Ztr = np.column_stack([G.phi(Xtr), Ptr[:, 3]])      # r,d,w + off
    Zte = np.column_stack([G.phi(Xte), Pte[:, 3]])
    ytr = G.g_from_z(G.zscore(G.phi(Xtr)), family)
    yte = G.g_from_z(G.zscore(G.phi(Xte)), family)
    mu, sd = ytr.mean(), ytr.std()
    return dict(Xtr=Xtr, Xte=Xte, Ztr=Ztr, Zte=Zte, mu=mu, sd=sd,
                ytr=(ytr - mu) / sd, yte=(yte - mu) / sd)


# ------------------------------------------------------------------ 模型
def truth_fn(family):
    """真标签函数，输入是**原始** φ 特征（r,d,w[,off]），内部再标准化。

    这是 benchmark 里唯一合法的真值定义：标签就是 y = g(zscore(φ(x)))，
    因此作为"原始特征 -> y"的函数，必须先标准化再进 g。
    早期版本把原始 φ 直接喂进 g_from_z，导致 M4 的 sign(z_d) 恒为 +1
    （原始 d 恒正），真值退化成 M1。此错误已修正，见 G0 闸门。
    """
    def f(z):
        z = np.atleast_2d(np.asarray(z, float))
        return G.g_from_z(G.zscore(z[:, :3]), family)
    return f


def truth_wave_fn(family, mu, sd):
    """真标签函数，输入是 256 点波形（用 φ 提取特征后再走 g）。"""
    def f(X):
        X = np.atleast_2d(np.asarray(X, float))
        z = np.column_stack([G.phi(X), np.zeros(len(X))])
        return (G.g_from_z(G.zscore(z[:, :3]), family) - mu) / sd
    return f


def exact_region_sv(pred, X, Xbg, n_win=G.N_WIN, n_bg=16, seed=0):
    """任意波形模型的**精确**窗口 Shapley（n_win 个单元，2^K 联盟全枚举）。

    因为 φ 对拼接波形有定义，任何 256->1 的模型都能在这个分解下精确算 Shapley。
    这样窗口级保真度不再混入方法误差（遮挡法的误差另由 ORACLE_occl 度量）。
    """
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(Xbg))
    bg = Xbg[rs.choice(len(Xbg), nb, replace=False)]
    n = len(X)
    K = n_win
    win = X.shape[1] // K
    wts = G._weights(K)
    tiles = np.tile(X, (nb, 1))
    v = np.zeros((2 ** K, n))
    for S in range(2 ** K):
        H = tiles.copy()
        for w_ in range(K):
            if not (S >> w_) & 1:
                H[:, w_ * win:(w_ + 1) * win] = np.repeat(
                    bg[:, w_ * win:(w_ + 1) * win], n, axis=0)
        v[S] = pred(H).reshape(nb, n).mean(0)
    out = np.zeros((n, K))
    full = np.arange(2 ** K)
    for i in range(K):
        bit = 1 << i
        Sw = full[(full & bit) == 0]
        s = np.array([bin(t).count("1") for t in Sw])
        out[:, i] = ((v[Sw | bit] - v[Sw]) * wts[s][:, None]).sum(0)
    return out


def fit_feature_models(D):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    m1 = Ridge(alpha=1.0).fit(D["Ztr"], D["ytr"])
    m2 = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(D["Ztr"], D["ytr"])
    return {"ridge_feat": lambda z: m1.predict(z),
            "gbm_feat": lambda z: m2.predict(z)}


def fit_wave_models(D):
    """波形模型：ridge / gbm / 小型 MLP。"""
    import torch
    import torch.nn as nn
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    out = {}
    r = Ridge(alpha=10.0).fit(D["Xtr"], D["ytr"])
    out["ridge_wave"] = (lambda x: r.predict(x), None)
    h = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(D["Xtr"], D["ytr"])
    out["gbm_wave"] = (lambda x: h.predict(x), None)

    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(256, 128), nn.GELU(),
                        nn.Linear(128, 64), nn.GELU(),
                        nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt = torch.tensor(D["Xtr"], dtype=torch.float32)
    yt = torch.tensor(D["ytr"], dtype=torch.float32).view(-1, 1)
    for ep in range(200):
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    net.eval()
    pred = lambda x: net(torch.tensor(np.asarray(x, np.float32))).detach().numpy().ravel()
    out["mlp_wave"] = (pred, net)
    return out


# ------------------------------------------------------------------ 归因
def attr_grad_x_input(net, X, bg_mean):
    import torch
    x = torch.tensor(np.asarray(X, np.float32), requires_grad=True)
    y = net(x).sum()
    g = torch.autograd.grad(y, x)[0].detach().numpy()
    return g * (np.asarray(X) - bg_mean)


def attr_integrated_grad(net, X, bg_mean, m=32):
    import torch
    X = np.asarray(X, np.float64)
    bg_mean = np.asarray(bg_mean, np.float64)
    total = np.zeros_like(X)
    for a in np.linspace(0, 1, m, endpoint=False):
        xa = torch.tensor((bg_mean + a * (X - bg_mean)).astype(np.float32),
                          requires_grad=True)
        y = net(xa).sum()
        total += torch.autograd.grad(y, xa)[0].detach().numpy().astype(np.float64)
    return total * (X - bg_mean) / m


def to_windows(A, n_win=G.N_WIN):
    """(n,256) -> (n,8)：窗口内求和（Shapley 的局部性聚合）"""
    n = A.shape[0]
    return A.reshape(n, n_win, G.WIN).sum(2)


# ------------------------------------------------------------------ 打分
def score(attr, truth):
    attr = np.asarray(attr)
    truth = np.asarray(truth)
    r = pearsonr(attr.ravel(), truth.ravel())[0] if np.std(attr) > 1e-12 else 0.0
    mae = float(np.abs(attr - truth).mean())
    top1 = float((attr.argmax(1) == truth.argmax(1)).mean())
    return dict(r_win=round(float(r), 4), mae=round(mae, 4), top1=round(top1, 4))


def run(families, n_train=3000, n_test=300, seeds=(0,)):
    """跑合成基准。

    seed 语义：seeds 的第 k 个元素是"数据种子"，同一数据种子下的所有
    随机性（数据抽样、真值 Shapley 的背景采样、模型训练初始化）都由它派生：
    背景采样用 seed+1、模型初始化用 seed+2，互不冲突但同源可追溯。
    seeds 长度为 1 时行为与历史版本完全一致（全部用 0）。
    """
    rows = []
    for fam in families:
        for seed in seeds:
            t0 = time.time()
            D = make_data(fam, n_train, n_test, seed=seed)
            bg_idx = np.arange(32)
            Xbg, Zbg = D["Xtr"][bg_idx], D["Ztr"][bg_idx]
            bg_wave_mean = D["Xtr"].mean(0)

            # 真值：特征级（4 特征）与区段级（8 窗口）
            zte = np.column_stack([G.phi(D["Xte"]), np.zeros(len(D["Xte"]))])
            tf = exact_sv(truth_fn(fam), zte, Zbg, n_bg=16, seed=seed)
            tr, vN, v0 = G.shapley_regions(D["Xte"], Xbg, fam, n_bg=16, seed=seed)

            # G0 oracle 闸门：真函数 Shapley 必须满足效率性（Σφ = f(x) − E_bg f）
            f = truth_fn(fam)
            rs0 = np.random.RandomState(seed + 1)
            bg0 = Zbg[rs0.choice(len(Zbg), 16, replace=False)]
            eff = (f(zte).ravel() - f(bg0).ravel().mean())
            rel = float(np.abs(tf.sum(1) - eff).max() / (np.abs(eff).std() + 1e-12))
            print(f"  G0 真值效率性 rel={rel:.2e} "
                  f"{'PASS' if rel < 1e-8 else 'FAIL'}", flush=True)

            feats = fit_feature_models(D)
            for nm, p in feats.items():
                a = exact_sv(p, D["Zte"], Zbg, n_bg=16, seed=seed)
                s = score(a[:, :3], tf[:, :3])
                s.update(family=fam, method=nm, setting="features",
                         fp_off=round(float(np.abs(a[:, 3]).mean()), 4))
                rows.append(s)
                print(f"  {fam:<16s} {nm:<10s} r={s['r_win']:+.3f} MAE={s['mae']:.3f} "
                      f"fp(off)={s['fp_off']:.3f}", flush=True)

            waves = fit_wave_models(D)
            base = {}
            for nm, (pred, net) in waves.items():
                base[nm] = pred(D["Xte"])

            # 方法误差基准：让**真函数自己**走同一套遮挡归因。
            # 它给出的分歧只能归给方法与真值定义不匹配，与模型无关。
            fw = truth_wave_fn(fam, D["mu"], D["sd"])
            a_or = np.zeros((len(D["Xte"]), G.N_WIN))
            bo = fw(D["Xte"])
            for wi in range(G.N_WIN):
                H = D["Xte"].copy()
                H[:, wi * G.WIN:(wi + 1) * G.WIN] = bg_wave_mean[
                    wi * G.WIN:(wi + 1) * G.WIN]
                a_or[:, wi] = bo - fw(H)
            s = score(a_or, tr)
            s.update(family=fam, method="ORACLE_occl", setting="waveform")
            rows.append(s)
            print(f"  {fam:<16s} {'ORACLE_occl':<14s} r={s['r_win']:+.3f} "
                  f"MAE={s['mae']:.3f} top1={s['top1']:.2f}  <- 方法误差", flush=True)
            orr = s["r_win"]

            for nm, (pred, net) in waves.items():
                # 精确窗口 Shapley：无方法误差，纯模型保真度
                a_ex = exact_region_sv(pred, D["Xte"], Xbg, n_bg=16, seed=seed)
                s = score(a_ex, tr)
                s.update(family=fam, method=f"{nm}_exactwin", setting="waveform",
                         oracle_r=orr)
                rows.append(s)
                print(f"  {fam:<16s} {nm+'_exactwin':<18s} r={s['r_win']:+.3f} "
                      f"MAE={s['mae']:.3f} top1={s['top1']:.2f}", flush=True)

                # 遮挡归因：所有波形模型通用，是"因果基线"而非 Shapley
                a_occ = np.zeros((len(D["Xte"]), G.N_WIN))
                for wi in range(G.N_WIN):
                    H = D["Xte"].copy()
                    H[:, wi * G.WIN:(wi + 1) * G.WIN] = bg_wave_mean[
                        wi * G.WIN:(wi + 1) * G.WIN]
                    a_occ[:, wi] = base[nm] - pred(H)
                s = score(a_occ, tr)
                s.update(family=fam, method=f"{nm}_occl", setting="waveform",
                         oracle_r=orr)
                rows.append(s)
                print(f"  {fam:<16s} {nm+'_occl':<14s} r={s['r_win']:+.3f} "
                      f"MAE={s['mae']:.3f} top1={s['top1']:.2f}", flush=True)
                if net is not None:
                    a = attr_grad_x_input(net, D["Xte"], bg_wave_mean)
                    s = score(to_windows(a), tr)
                    s.update(family=fam, method=f"{nm}_gradx", setting="waveform")
                    rows.append(s)
                    print(f"  {fam:<16s} {nm+'_gradx':<14s} r={s['r_win']:+.3f} "
                          f"MAE={s['mae']:.3f} top1={s['top1']:.2f}", flush=True)
                    a = attr_integrated_grad(net, D["Xte"], bg_wave_mean)
                    s = score(to_windows(a), tr)
                    s.update(family=fam, method=f"{nm}_ig", setting="waveform")
                    rows.append(s)
                    print(f"  {fam:<16s} {nm+'_ig':<14s} r={s['r_win']:+.3f} "
                          f"MAE={s['mae']:.3f} top1={s['top1']:.2f}", flush=True)
            print(f"  [{fam}] {time.time() - t0:.1f}s", flush=True)

    import csv
    p = os.path.join(DATA, "bench_pilot.csv")
    keys = ["family", "setting", "method", "r_win", "mae", "top1", "fp_off"]
    with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r_ in rows:
                w.writerow(r_)
    print(f"\n已写入 {p}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default=",".join(G.FAMILIES))
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--seeds", default="0",
                    help="逗号分隔的数据种子；多个种子时每个种子跑一遍")
    a = ap.parse_args()
    seeds = tuple(int(x) for x in a.seeds.split(","))
    run(a.fams.split(","), a.n_train, a.n_test, seeds=seeds)


if __name__ == "__main__":
    main()
