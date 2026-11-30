"""真实脉波数据上的归因可复现性审计（Stage 5）。

没有真值，所以不能算保真度。能算的是**跨假设类一致性**：
同一批数据、同一套单元、同一套精确 Shapley，只换模型类，归因是否一致。
若不一致，说明归因是"建模选择的产物"，而不是数据的性质。

指标
----
pair_r    三个模型类两两之间、窗口级精确 Shapley 的相关（跨样本×窗口合并）。
          这是可复现性的上界：如果你换一个模型类结论就变，那结论不稳健。
cid       混合点上的跨类分歧（自归一），与 pair_r 互补：前者测函数分歧，
          后者测归因分歧。
top1_agr  三个类的"最大归因窗口"一致率。

同时给出因果参数划分（r,d,w）下的同一组指标作为对照：若参数划分下一致性
明显更高，说明波形窗口这个单元选择本身是问题所在。

用法
----
python bench/real_audit.py
"""
import csv
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen as G            # noqa: E402
import run_bench as RB     # noqa: E402

DATA = os.path.join(ROOT, "data")
SRC = ("rad", "bra", "car", "ppg")


def load_src(src):
    import probe_what as PW
    X, T = PW.load(src)
    y = T["SBP_a"].values.astype(np.float64)
    mu, sd = y.mean(), y.std()
    return X, (y - mu) / sd


def main(seed=0, out_csv=None):
    from law import model_factories, window_hybrids, feature_hybrids

    FAC = model_factories()
    rows = []
    for src in SRC:
        t0 = time.time()
        X, y = load_src(src)
        rs = np.random.RandomState(seed)
        ii = rs.permutation(len(y))
        tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]
        Xtr, ytr, Xte = X[tr], y[tr], X[te]
        Xbg = Xtr[:32]
        print(f"\n=== {src} n={len(y)} train={len(tr)} ===", flush=True)

        # 波形窗口划分
        Hyb = window_hybrids(Xte[:120], Xbg, G.N_WIN, n_bg=16, seed=seed)
        sv, hp, rho = {}, {}, {}
        for nm, fac in FAC.items():
            pf = fac(Xtr, ytr)
            sv[nm] = RB.exact_region_sv(pf, Xte, Xbg, n_win=G.N_WIN, n_bg=16,
                                        seed=seed)
            hp[nm] = pf(Hyb).ravel()
            rho[nm] = spearmanr(pf(Xte), y[te]).statistic

        ks = list(FAC)
        pr = [float(pearsonr(sv[a].ravel(), sv[b].ravel())[0])
              for a, b in _pairs(ks)]
        top1 = [float((sv[a].argmax(1) == sv[b].argmax(1)).mean())
                for a, b in _pairs(ks)]
        cid = {}
        for nm in ks:
            others = [hp[j] for j in ks if j != nm]
            cid[nm] = float(np.abs(hp[nm] - np.mean(others, 0)).mean()
                            / (hp[nm].std() + 1e-12))
        rows.append(dict(source=src, unit="window8", n=int(len(y)),
                         pair_r_mean=round(float(np.mean(pr)), 4),
                         pair_r_min=round(float(np.min(pr)), 4),
                         top1_mean=round(float(np.mean(top1)), 4),
                         cid_mean=round(float(np.mean(list(cid.values()))), 4),
                         rho_ridge=round(float(rho["ridge"]), 4),
                         rho_gbm=round(float(rho["gbm"]), 4),
                         rho_mlp=round(float(rho["mlp"]), 4)))
        print(f"  window8  跨类 pair_r 均值={np.mean(pr):+.3f} "
              f"(最小 {np.min(pr):+.3f})  top1一致={np.mean(top1):.2f} "
              f"CID={np.mean(list(cid.values())):.3f}", flush=True)
        print(f"  window8  预测 rho: ridge={rho['ridge']:+.3f} "
              f"gbm={rho['gbm']:+.3f} mlp={rho['mlp']:+.3f}", flush=True)

        # 对照：因果参数划分（3 单元）
        ztr = np.column_stack([G.phi(Xtr), np.zeros(len(Xtr))])
        zte = np.column_stack([G.phi(Xte), np.zeros(len(Xte))])
        pte = np.column_stack([G.phi(Xte), np.zeros(len(Xte))])
        HybF = feature_hybrids(pte, np.column_stack([G.phi(Xtr), np.zeros(len(Xtr))])[:32],
                               n_bg=16, seed=seed)
        svf, hpf = {}, {}
        for nm, fac in FAC.items():
            pf = fac(ztr, ytr)
            svf[nm] = RB.exact_sv(pf, zte, ztr[:32], n_bg=16, seed=seed)
            hpf[nm] = pf(HybF).ravel()
        prf = [float(pearsonr(svf[a].ravel(), svf[b].ravel())[0])
               for a, b in _pairs(ks)]
        t1f = [float((svf[a].argmax(1) == svf[b].argmax(1)).mean())
               for a, b in _pairs(ks)]
        cidf = float(np.mean([np.abs(hpf[nm] - np.mean(
            [hpf[j] for j in ks if j != nm], 0)).mean() / (hpf[nm].std() + 1e-12)
            for nm in ks]))
        rows.append(dict(source=src, unit="causal3", n=int(len(y)),
                         pair_r_mean=round(float(np.mean(prf)), 4),
                         pair_r_min=round(float(np.min(prf)), 4),
                         top1_mean=round(float(np.mean(t1f)), 4),
                         cid_mean=round(float(cidf), 4),
                         rho_ridge=round(float(rho["ridge"]), 4),
                         rho_gbm=round(float(rho["gbm"]), 4),
                         rho_mlp=round(float(rho["mlp"]), 4)))
        print(f"  causal3  跨类 pair_r 均值={np.mean(prf):+.3f} "
              f"(最小 {np.min(prf):+.3f})  top1一致={np.mean(t1f):.2f} "
              f"CID={cidf:.3f}", flush=True)
        print(f"  [{src}] {time.time() - t0:.1f}s", flush=True)

    p = out_csv or os.path.join(DATA, "bench_real_audit.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n已写入 {p}", flush=True)


def _pairs(ks):
    import itertools
    return list(itertools.combinations(ks, 2))


if __name__ == "__main__":
    main()
