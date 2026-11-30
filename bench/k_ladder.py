"""K 阶梯稳健性：两级定律是不是 K 的假象？

问题
----
30 号报告的主表里，单元粒度只到 K=8。审稿人一定会问：保真度随粒度下降
（causal3 0.943 → window8 0.812）是不是只因为"窗口变粗"？如果是，那么把
K 继续加大，保真度应该继续单调上升并最终逼近 causal3，两级定律就没有内容。

做法
----
把窗口粒度拉到 K ∈ {2,4,8,16}，**全班用同一种估计量**（置换采样 Shapley，
n_perm 次、n_bg 个背景），保证 K 之间可比。K=8 的精确解（2^8 全枚举）另算一遍，
用来说明"采样估计量本身没有把趋势做出来"。

注意：置换采样的联盟分布（先均匀抽排列，再取前缀）与精确版的均匀 2^K 分布
不同，所以本文件的 dist / hybrid_agree 只能与本文件内部比较，不能和
bench_law.csv 的同名列比。

用法
----
python bench/k_ladder.py --smoke      # 单族、小预算
python bench/k_ladder.py             # 四族全量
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
import law as LW           # noqa: E402
import run_bench as RB     # noqa: E402

DATA = os.path.join(os.path.dirname(HERE), "data")
KS = (2, 4, 8, 16)
N_PERM = 64
N_BG = 8
K_BOOT = 5


# ------------------------------------------------------------------ 置换采样
def _mix_blocks(X, bg, K, n_perm, seed):
    """按排列生成 (K+1) 个联盟的混合波形，顺序由 seed 决定，可复现。"""
    rs = np.random.RandomState(seed)
    n, L = X.shape
    nb = len(bg)
    win = L // K
    Xt = np.tile(X, (nb, 1))              # 行序 b*n + i
    Bt = np.repeat(bg, n, axis=0)         # 同一行序，保证逐样本配对
    Xb = [Xt[:, i * win:(i + 1) * win] for i in range(K)]
    Bb = [Bt[:, i * win:(i + 1) * win] for i in range(K)]
    for _ in range(n_perm):
        order = rs.permutation(K)
        cur = np.zeros(K, bool)
        masks = [cur.copy()]
        for j in range(K):
            cur[order[j]] = True
            masks.append(cur.copy())
        H = np.stack([np.hstack([Xb[i] if m[i] else Bb[i] for i in range(K)])
                      for m in masks])
        yield order, H


def perm_shapley(pred, X, Xbg, K, n_perm=N_PERM, n_bg=N_BG, seed=0):
    """置换采样 Shapley。返回 (phi(n,K), 混合点上的预测值, 背景, 混合点输入子样本)。"""
    nb = min(n_bg, len(Xbg))
    rs0 = np.random.RandomState(seed + 7)
    bg = Xbg[rs0.choice(len(Xbg), nb, replace=False)]
    n, L = X.shape
    phi = np.zeros((n, K))
    hyb, keep = [], []
    rsx = np.random.RandomState(seed + 101)
    for p_i, (order, H) in enumerate(_mix_blocks(X, bg, K, n_perm, seed)):
        flat = H.reshape(-1, L)
        v = pred(flat).reshape(K + 1, nb, n).mean(1)
        for j in range(K):
            phi[:, order[j]] += (v[j + 1] - v[j]) / n_perm
        hyb.append(pred(flat))
        if sum(len(z) for z in keep) < 3000:      # 只留 3000 个混合点算集成离散度
            k_ = max(1, 3000 // max(1, n_perm))
            keep.append(flat[rsx.choice(len(flat), k_, replace=False)])
    return phi, np.concatenate(hyb), bg, np.vstack(keep)


def exact_window_sv(pred, X, Xbg, K, n_bg=N_BG, seed=0):
    """K<=8 时的精确解，仅用于校验采样估计量。"""
    nb = min(n_bg, len(Xbg))
    rs0 = np.random.RandomState(seed + 7)
    bg = Xbg[rs0.choice(len(Xbg), nb, replace=False)]
    return RB.exact_region_sv(pred, X, bg, n_win=K, n_bg=nb, seed=seed)


# ------------------------------------------------------------------ 主流程
def run_family(fam, n_train, n_test, ks, n_perm, n_bg, k_boot, seed=0):
    """跑一个机制族。seed 派生规则与 run_bench.run 一致：
    数据抽样用 seed、背景采样与真值 Shapley 用 seed+1、模型初始化用 seed+2。"""
    D = RB.make_data(fam, n_train, n_test, seed=seed)
    Xbg, Zbg = D["Xtr"][:32], D["Ztr"][:32]
    fw = RB.truth_wave_fn(fam, D["mu"], D["sd"])
    ff = RB.truth_fn(fam)
    FAC = LW.model_factories()
    zte = np.column_stack([G.phi(D["Xte"]), np.zeros(len(D["Xte"]))])
    rows, val = [], []
    print(f"\n=== {fam} ===", flush=True)

    # causal3（特征空间，精确 2^4）：作为阶梯的上端锚点
    truth3 = RB.exact_sv(ff, zte, Zbg, n_bg=16, seed=seed)[:, :3]
    Hyb3 = LW.feature_hybrids(zte, Zbg, n_bg=16, seed=seed)
    th3 = ff(Hyb3).ravel()
    preds3 = {}
    for nm, fac in FAC.items():
        pf = fac(D["Ztr"], D["ytr"])
        preds3[nm] = pf(Hyb3).ravel()
        s = RB.score(RB.exact_sv(pf, zte, Zbg, n_bg=16, seed=seed)[:, :3], truth3)
        rows.append(dict(family=fam, unit="causal3", K=3, model=nm, n_perm=0,
                         fid_r=s["r_win"], top1=s["top1"], mae=s["mae"],
                         hybrid_agree=round(float(pearsonr(preds3[nm], th3)[0]), 4),
                         dist=0.0, ens_disp=np.nan,
                         rho_pred=round(float(spearmanr(pf(D["Zte"]),
                                                        D["yte"]).statistic), 4)))
        print(f"  causal3   {nm:<6s} fid={s['r_win']:+.3f}", flush=True)

    for K in ks:
        t0 = time.time()
        truth, th_pred, _, _ = perm_shapley(fw, D["Xte"], Xbg, K, n_perm, n_bg, seed=seed)
        models = {}
        for nm, fac in FAC.items():
            pf = fac(D["Xtr"], D["ytr"])
            phi, ph, _, hybX = perm_shapley(pf, D["Xte"], Xbg, K, n_perm, n_bg, seed=seed)
            s = RB.score(phi, truth)
            ha = float(pearsonr(ph, th_pred)[0])
            models[nm] = dict(pf=pf, fac=fac, phi=phi, ph=ph, hybX=hybX)
            rows.append(dict(family=fam, unit=f"window{K}", K=K, model=nm,
                             n_perm=n_perm, fid_r=s["r_win"], top1=s["top1"],
                             mae=s["mae"], hybrid_agree=round(ha, 4),
                             rho_pred=round(float(spearmanr(pf(D["Xte"]),
                                                            D["yte"]).statistic), 4),
                             dist=float("nan"),
                             ens_disp=np.nan))
            print(f"  window{K:<3d} {nm:<6s} fid={s['r_win']:+.3f} "
                  f"top1={s['top1']:.3f} agree={ha:+.3f}", flush=True)

        # 证书：bootstrap 重采样同 factory 重训，混合点预测离散度（自归一）
        for nm, mo in models.items():
            ens = []
            rs = np.random.RandomState(seed)
            for _ in range(k_boot):
                ii = rs.choice(len(D["Xtr"]), len(D["Xtr"]), replace=True)
                ens.append(mo["fac"](D["Xtr"][ii], D["ytr"][ii]))
            hp = np.array([e(mo["hybX"]) for e in ens])
            tp = np.array([e(D["Xte"]) for e in ens])
            disp = float(hp.std(0).mean() / (tp.std(0).mean() + 1e-12))
            for r in rows:
                if (r["family"] == fam and r["unit"] == f"window{K}"
                        and r["model"] == nm):
                    r["ens_disp"] = round(disp, 4)
            print(f"  window{K:<3d} {nm:<6s} ens_disp={disp:.3f}", flush=True)

        # 校验：K<=8 时采样 vs 精确
        if K <= 8:
            ex_t = exact_window_sv(fw, D["Xte"], Xbg, K, n_bg, seed=seed)
            for nm in FAC:
                ex_m = exact_window_sv(models[nm]["pf"], D["Xte"], Xbg, K, n_bg, seed=seed)
                val.append(dict(family=fam, K=K, model=nm,
                                sv_rho=round(float(spearmanr(
                                    ex_m.ravel(), models[nm]["phi"].ravel()).statistic), 4),
                                fid_exact=RB.score(ex_m, ex_t)["r_win"],
                                fid_perm=RB.score(models[nm]["phi"], truth)["r_win"]))
        print(f"  [K={K}] {time.time() - t0:.1f}s", flush=True)
    return rows, val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fam", default=None)
    ap.add_argument("--ks", default=None)
    ap.add_argument("--nperm", type=int, default=N_PERM)
    ap.add_argument("--seeds", default="0",
                    help="逗号分隔的数据种子；多个种子时每个种子跑一遍")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]

    fams = [a.fam] if a.fam else list(G.FAMILIES)
    ks = tuple(int(x) for x in a.ks.split(",")) if a.ks else KS
    if a.smoke:
        fams, ks = fams[:1], (4, 8)
        n_train, n_test, nperm, kb = 800, 60, 16, 2
    else:
        n_train, n_test, nperm, kb = 3000, 240, a.nperm, K_BOOT

    rows, val = [], []
    for seed in seeds:
        for fam in fams:
            r1, v1 = run_family(fam, n_train, n_test, ks, nperm, N_BG, kb, seed=seed)
            if len(seeds) > 1:
                for r in r1:
                    r["seed"] = seed
                for v in v1:
                    v["seed"] = seed
            rows += r1
            val += v1

    suffix = "_smoke" if a.smoke else ""
    if len(seeds) > 1:
        suffix += "_seeds" + "_".join(str(x) for x in seeds)
    p = os.path.join(DATA, f"k_ladder{suffix}.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        fields = ["family", "unit", "K", "model", "n_perm",
                  "fid_r", "top1", "mae", "hybrid_agree",
                  "dist", "ens_disp", "rho_pred"]
        if len(seeds) > 1:
            fields.append("seed")
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\n已写入 {p}（{len(rows)} 行）", flush=True)
    if val:
        p2 = os.path.join(DATA, f"k_ladder_validate{suffix}.csv")
        with open(p2, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["family", "K", "model", "sv_rho",
                                              "fid_exact", "fid_perm"])
            w.writeheader()
            for row in val:
                w.writerow(row)
        print(f"已写入 {p2}（{len(val)} 行）", flush=True)


if __name__ == "__main__":
    main()
