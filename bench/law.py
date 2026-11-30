"""归因保真度的两级定律 + 无真值证书（Stage 4，正式版）。

三个量
------
fid_r         模型在该单元划分下的**精确** Shapley 与真值精确 Shapley 的相关。
hybrid_agree  模型与真函数在 Shapley 混合点上的预测一致度（机制变量，仅在
              基准里可算，用于诊断"为什么掉"）。
ens_disp      bootstrap 集成在混合点上的预测离散度（自归一）。**不需要真值**，
              是唯一能迁移到真实数据的量。

两个假设
--------
H1 两级定律：单元与机制对齐时（causal3），保真度在模型间跨度大，且与模型
   是否正确捕获机制同向；单元被聚合时（windowK），保真度整体塌到一个窄带，
   模型间差异被压平。
   判据：spread(causal3) / spread(window8) > 2，且
        Spearman(fid_r, 模型对真机制的对齐度) 在 causal3 下 > 0.8。
H2 证书：ens_disp 与 fid_r 跨全部 (单元 × 模型) 单元负相关，|Spearman| > 0.6。
   对照：模型在测试集上的预测精度与 fid_r 的相关应显著更弱。

用法
----
python bench/law.py                # 四机制族全量
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen as G            # noqa: E402
import run_bench as RB     # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data")


# ------------------------------------------------------------------ 混合点
def window_hybrids(X, Xbg, K, n_bg=16, seed=0):
    rs = np.random.RandomState(seed)
    bg = Xbg[rs.choice(len(Xbg), min(n_bg, len(Xbg)), replace=False)]
    win = X.shape[1] // K
    out = []
    for S in range(2 ** K):
        H = np.tile(X, (len(bg), 1))
        for w_ in range(K):
            if not (S >> w_) & 1:
                H[:, w_ * win:(w_ + 1) * win] = np.repeat(
                    bg[:, w_ * win:(w_ + 1) * win], len(X), axis=0)
        out.append(H)
    return np.vstack(out)


def feature_hybrids(Z, Zbg, n_bg=16, seed=0):
    rs = np.random.RandomState(seed)
    bg = Zbg[rs.choice(len(Zbg), min(n_bg, len(Zbg)), replace=False)]
    M = Z.shape[1]
    out = []
    for S in range(2 ** M):
        A = np.tile(bg, (len(Z), 1))
        for i in range(M):
            if (S >> i) & 1:
                A[:, i] = np.repeat(Z[:, i], len(bg))
        out.append(A)
    return np.vstack(out)


def manifold_dist(X):
    P = np.column_stack([G.phi(X), np.zeros(len(X))])
    return float(np.linalg.norm(X - G.wave(P), axis=1).mean()
                 / (np.linalg.norm(X, axis=1).mean() + 1e-12))


# ------------------------------------------------------------------ 建模
def model_factories():
    """返回 name -> factory(Z, y) -> predict(Z)。重训时调用同一个 factory，
    保证"集成"确实是同一假设类的不同样本，而不是不同类的混合。"""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    import torch
    import torch.nn as nn

    def f_ridge(Z, y):
        m = Ridge(alpha=1.0).fit(Z, y)
        return m.predict

    def f_gbm(Z, y):
        m = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(Z, y)
        return m.predict

    def f_mlp(Z, y):
        torch.manual_seed(len(y) % 997)
        d = Z.shape[1]
        h = 64 if d < 16 else 128
        net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, 64),
                            nn.GELU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3 if d > 16 else 2e-3)
        Zt = torch.tensor(np.asarray(Z, np.float32))
        yt = torch.tensor(np.asarray(y, np.float32)).view(-1, 1)
        for _ in range(300 if d > 16 else 400):
            opt.zero_grad(); ((net(Zt) - yt) ** 2).mean().backward(); opt.step()
        net.eval()
        return lambda z: net(torch.tensor(np.asarray(z, np.float32))
                             ).detach().numpy().ravel()

    return {"ridge": f_ridge, "gbm": f_gbm, "mlp": f_mlp}


# ------------------------------------------------------------------ 主流程
def run(families, n_train=3000, n_test=240, K_boot=5, units=(3, 2, 4, 8)):
    rows = []
    for fam in families:
        t0 = time.time()
        D = RB.make_data(fam, n_train, n_test, seed=0)
        Xbg, Zbg = D["Xtr"][:32], D["Ztr"][:32]
        fw = RB.truth_wave_fn(fam, D["mu"], D["sd"])
        ff = RB.truth_fn(fam)
        zte = np.column_stack([G.phi(D["Xte"]), np.zeros(len(D["Xte"]))])
        FAC = model_factories()
        print(f"\n=== {fam} ===", flush=True)

        for unit in units:
            if unit == 3:                       # 因果参数划分
                truth = RB.exact_sv(ff, zte, Zbg, n_bg=16, seed=0)[:, :3]
                Hyb = feature_hybrids(zte, Zbg, n_bg=16, seed=0)
                th = ff(Hyb).ravel()
                Ztr_ = D["Ztr"]
                kind = "causal3"
                dist = 0.0
                space = "feat"
            else:
                truth = RB.exact_region_sv(fw, D["Xte"], Xbg, n_win=unit,
                                           n_bg=16, seed=0)
                Hyb = window_hybrids(D["Xte"], Xbg, unit, n_bg=16, seed=0)
                th = fw(Hyb).ravel()
                Ztr_ = D["Xtr"]
                kind = f"window{unit}"
                dist = manifold_dist(Hyb)
                space = "wave"

            hp_all, a_all, pf_all = {}, {}, {}
            for nm, fac in FAC.items():
                pf = fac(Ztr_, D["ytr"])
                pf_all[nm] = pf
                if space == "feat":
                    a_all[nm] = RB.exact_sv(pf, zte, Zbg, n_bg=16, seed=0)[:, :3]
                else:
                    a_all[nm] = RB.exact_region_sv(pf, D["Xte"], Xbg, n_win=unit,
                                                   n_bg=16, seed=0)
                hp_all[nm] = pf(Hyb).ravel()

            for nm, pf in pf_all.items():
                a, ph = a_all[nm], hp_all[nm]
                s = RB.score(a, truth)
                ha = float(pearsonr(ph, th)[0])

                # 证书：bootstrap 重采样后**用同一 factory** 重训
                rs = np.random.RandomState(0)
                ens = []
                for _ in range(K_boot):
                    ii = rs.choice(len(Ztr_), len(Ztr_), replace=True)
                    ens.append(fac(Ztr_[ii], D["ytr"][ii]))
                Xin = D["Xte"] if space == "wave" else D["Zte"]
                hp = np.array([e(Hyb).ravel() for e in ens])
                tp = np.array([e(Xin).ravel() for e in ens])
                disp = float(hp.std(0).mean() / (tp.std(0).mean() + 1e-12))

                # CID：与其它假设类在混合点上的分歧（不需要真值）
                others = [hp_all[j] for j in hp_all if j != nm]
                sd_te = float(pf(Xin).std()) + 1e-12
                cid = float(np.abs(ph - np.mean(others, 0)).mean() / sd_te)

                rho = spearmanr(pf(Xin), D["yte"]).statistic
                rows.append(dict(family=fam, unit=kind, K=unit, model=nm,
                                 fid_r=round(s["r_win"], 4), mae=s["mae"],
                                 top1=s["top1"], dist=round(dist, 4),
                                 hybrid_agree=round(ha, 4),
                                 ens_disp=round(disp, 4), cid=round(cid, 4),
                                 rho_pred=round(float(rho), 4)))
                print(f"  {kind:<9s} {nm:<6s} fid={s['r_win']:+.3f} "
                      f"agree={ha:+.3f} disp={disp:.3f} cid={cid:.3f} "
                      f"rho={rho:+.3f}", flush=True)
        print(f"  [{fam}] {time.time() - t0:.1f}s", flush=True)

    p = os.path.join(DATA, "bench_law.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family", "unit", "K", "model",
                                          "fid_r", "mae", "top1", "dist",
                                          "hybrid_agree", "ens_disp", "cid",
                                          "rho_pred"])
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\n已写入 {p}", flush=True)
    analyse(rows)
    return rows


def analyse(rows):
    fid = np.array([r["fid_r"] for r in rows])
    ag = np.array([r["hybrid_agree"] for r in rows])
    dp = np.array([r["ens_disp"] for r in rows])
    cd = np.array([r["cid"] for r in rows])
    rp = np.array([r["rho_pred"] for r in rows])
    ds = np.array([r["dist"] for r in rows])
    print("\n=== 跨全部单元检验 ===", flush=True)
    print(f"  H2 Spearman(ens_disp, fid) = {spearmanr(dp, fid).statistic:+.3f}")
    print(f"  H2' Spearman(CID, fid)     = {spearmanr(cd, fid).statistic:+.3f}")
    print(f"     参照 Spearman(rho_pred, fid) = {spearmanr(rp, fid).statistic:+.3f}")
    print(f"     参照 Spearman(hybrid_agree, fid) = {spearmanr(ag, fid).statistic:+.3f}")
    print(f"     参照 Spearman(dist, fid) = {spearmanr(ds, fid).statistic:+.3f}")
    for u in sorted(set(r["unit"] for r in rows)):
        sub = [r for r in rows if r["unit"] == u]
        f = np.array([r["fid_r"] for r in sub])
        print(f"  {u:<9s} n={len(sub)} fid 均值={f.mean():.3f} "
              f"标准差={f.std():.3f} 范围[{f.min():.3f},{f.max():.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default=",".join(G.FAMILIES))
    ap.add_argument("--n-test", type=int, default=240)
    a = ap.parse_args()
    run(a.fams.split(","), n_test=a.n_test)


if __name__ == "__main__":
    main()
