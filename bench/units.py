"""粒度阶梯：解释单元的划分方式如何决定归因保真度的天花板。

主张
----
Shapley 的可信度不由模型决定，而由**单元划分诱导的混合点是否可实化**决定。
对因果参数划分（r,d,w），任意组合都能生成一条合法脉搏波 -> 混合点都在流形上，
保真度可达 1.0；对波形窗口划分，拼接出的波形一般不是任何真实脉搏波 -> 混合点
离开流形，保真度出现与模型无关的天花板。

度量
----
manifold_dist：混合波形到"合法脉搏波流形"的相对距离。
    用 φ 投影近似：d(h) = ||h − wave([φ(h), 0])|| / ||h||。
    取所有联盟、所有样本的均值。因果参数划分下该值应≈0（构造上严格为 0）。
fid_r：模型在该划分下的**精确** Shapley 与真值精确 Shapley 的相关。

用法
----
python bench/units.py                  # 四机制 × K∈{2,4,8} × 三模型
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen as G            # noqa: E402
import run_bench as RB     # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data")


def hyphen_note():
    return None


def manifold_dist(X):
    """混合波形到合法脉搏波流形的相对距离（φ 投影残差）。"""
    P = np.column_stack([G.phi(X), np.zeros(len(X))])
    R = G.wave(P)
    return float(np.linalg.norm(X - R, axis=1).mean()
                 / (np.linalg.norm(X, axis=1).mean() + 1e-12))


def ladder(families, n_train=3000, n_test=240, Ks=(2, 4, 8), seeds=(0,)):
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    import torch
    import torch.nn as nn

    rows = []
    for fam in families:
        t0 = time.time()
        D = RB.make_data(fam, n_train, n_test, seed=0)
        Xbg = D["Xtr"][:32]
        fw = RB.truth_wave_fn(fam, D["mu"], D["sd"])

        r = Ridge(alpha=10.0).fit(D["Xtr"], D["ytr"])
        g = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(
            D["Xtr"], D["ytr"])
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(256, 128), nn.GELU(),
                            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        Xt = torch.tensor(D["Xtr"], dtype=torch.float32)
        yt = torch.tensor(D["ytr"], dtype=torch.float32).view(-1, 1)
        for _ in range(200):
            opt.zero_grad()
            ((net(Xt) - yt) ** 2).mean().backward()
            opt.step()
        net.eval()
        m = {"ridge": r.predict, "gbm": g.predict,
             "mlp": lambda x: net(torch.tensor(np.asarray(x, np.float32))
                                  ).detach().numpy().ravel()}

        # 因果参数划分（对照，K=3，流形距离按构造为 0）。此处必须用特征模型。
        rf = Ridge(alpha=1.0).fit(D["Ztr"], D["ytr"])
        gf = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(
            D["Ztr"], D["ytr"])
        torch.manual_seed(1)
        nf = nn.Sequential(nn.Linear(4, 64), nn.GELU(),
                           nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        opt2 = torch.optim.Adam(nf.parameters(), 2e-3)
        Zt = torch.tensor(D["Ztr"], dtype=torch.float32)
        for _ in range(400):
            opt2.zero_grad()
            ((nf(Zt) - yt) ** 2).mean().backward()
            opt2.step()
        nf.eval()
        featm = {"ridge": rf.predict, "gbm": gf.predict,
                 "mlp": lambda z: nf(torch.tensor(np.asarray(z, np.float32))
                                     ).detach().numpy().ravel()}
        zte = np.column_stack([G.phi(D["Xte"]), np.zeros(len(D["Xte"]))])
        Zbg = D["Ztr"][:32]
        tf = RB.exact_sv(RB.truth_fn(fam), zte, Zbg, n_bg=16, seed=0)[:, :3]
        for nm, p in featm.items():
            a = RB.exact_sv(p, D["Zte"], Zbg, n_bg=16, seed=0)[:, :3]
            rr = float(pearsonr(a.ravel(), tf.ravel())[0])
            rows.append(dict(family=fam, unit="causal3", K=3, model=nm,
                             fid_r=round(rr, 4),
                             mae=round(float(np.abs(a - tf).mean()), 4),
                             top1="", dist=0.0))
            print(f"  {fam:<16s} causal3 K=3 {nm:<6s} r={rr:+.3f} dist=0.000",
                  flush=True)

        for K in Ks:
            tr = RB.exact_region_sv(fw, D["Xte"], Xbg, n_win=K, n_bg=16, seed=0)
            # 混合点集合（用于流形距离），与 Shapley 同分布
            nb = 16
            rs = np.random.RandomState(0)
            bgi = rs.choice(len(Xbg), nb, replace=False)
            bg = Xbg[bgi]
            win = 256 // K
            hyb = []
            for S in range(2 ** K):
                H = np.tile(D["Xte"], (nb, 1))
                for w_ in range(K):
                    if not (S >> w_) & 1:
                        H[:, w_ * win:(w_ + 1) * win] = np.repeat(
                            bg[:, w_ * win:(w_ + 1) * win], len(D["Xte"]), axis=0)
                hyb.append(H)
            hyb = np.vstack(hyb)
            md = manifold_dist(hyb)
            for nm in m:
                a = RB.exact_region_sv(m[nm], D["Xte"], Xbg, n_win=K,
                                       n_bg=16, seed=0)
                rr = float(pearsonr(a.ravel(), tr.ravel())[0])
                s = RB.score(a, tr)
                rows.append(dict(family=fam, unit=f"window{K}", K=K, model=nm,
                                 fid_r=round(rr, 4), mae=s["mae"],
                                 top1=s["top1"], dist=round(md, 4)))
                print(f"  {fam:<16s} window{K} K={K} {nm:<6s} r={rr:+.3f} "
                      f"top1={s['top1']:.2f} dist={md:.3f}", flush=True)
        print(f"  [{fam}] {time.time() - t0:.1f}s", flush=True)

    p = os.path.join(DATA, "bench_units.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family", "unit", "K", "model",
                                          "fid_r", "mae", "top1", "dist"])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\n已写入 {p}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default=",".join(G.FAMILIES))
    a = ap.parse_args()
    ladder(a.fams.split(","))


if __name__ == "__main__":
    main()
