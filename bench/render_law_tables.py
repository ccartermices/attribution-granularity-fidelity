"""从 bench_law.csv / bench_real_audit.csv 渲染表格，禁止手写数字。"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def md(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    L = pd.read_csv(os.path.join(DATA, "bench_law.csv"))
    fams = ["M1_additive", "M2_interaction", "M3_nonmonotone", "M4_signflip"]
    units = ["causal3", "window2", "window4", "window8"]

    print("### T1 保真度 fid_r（精确 Shapley vs 真值）\n")
    rows = []
    for fam in fams:
        for u in units:
            sub = L[(L.family == fam) & (L.unit == u)]
            d = {r.model: r.fid_r for r in sub.itertuples()}
            rows.append([fam, u, f"{d['ridge']:.3f}", f"{d['gbm']:.3f}",
                         f"{d['mlp']:.3f}",
                         f"{d['gbm'] - d['ridge']:+.3f}"])
    print(md(["机制", "单元", "ridge", "gbm", "mlp", "MCI=gbm−ridge"], rows))

    print("\n### T2 两级结构：单元粒度决定保真度的分布\n")
    rows = []
    for u in units:
        f = L[L.unit == u].fid_r.values
        rows.append([u, f"{f.mean():.3f}", f"{f.std():.3f}",
                     f"{f.min():.3f}", f"{f.max():.3f}",
                     f"{f.max() - f.min():.3f}"])
    print(md(["单元", "均值", "标准差", "最小", "最大", "跨度"], rows))

    print("\n### T3 证书与机制的预测力（跨 48 个单元）\n")
    fid = L.fid_r.values
    rows = []
    for k, lab in [("hybrid_agree", "混合点一致度（机制，需真值）"),
                   ("ens_disp", "bootstrap 混合点离散（**不需真值**）"),
                   ("cid", "跨类混合点分歧（不需真值）"),
                   ("dist", "流形距离（不需真值）"),
                   ("rho_pred", "测试集预测精度（不需真值）")]:
        rows.append([lab, f"{spearmanr(L[k].values, fid).statistic:+.3f}"])
    print(md(["量", "Spearman(·, fid_r)"], rows))

    print("\n### T4 机制捕获指数 MCI 与预测增益的关系\n")
    rows = []
    for fam in fams:
        sub = L[(L.family == fam) & (L.unit == "causal3")]
        d = {r.model: r for r in sub.itertuples()}
        mci = d["gbm"].fid_r - d["ridge"].fid_r
        drho = d["gbm"].rho_pred - d["ridge"].rho_pred
        rows.append([fam, f"{d['ridge'].rho_pred:.3f}", f"{d['gbm'].rho_pred:.3f}",
                     f"{drho:+.3f}", f"{d['ridge'].fid_r:.3f}",
                     f"{d['gbm'].fid_r:.3f}", f"{mci:+.3f}"])
    print(md(["机制", "ρ ridge", "ρ gbm", "Δρ", "fid ridge", "fid gbm",
              "MCI"], rows))

    p = os.path.join(DATA, "bench_real_audit.csv")
    if os.path.exists(p):
        R = pd.read_csv(p)
        print("\n### T5 真实四源：跨假设类归因一致性\n")
        rows = []
        for src in ["rad", "bra", "car", "ppg"]:
            for u in ["causal3", "window8"]:
                s = R[(R.source == src) & (R.unit == u)]
                if len(s) == 0:
                    continue
                s = s.iloc[0]
                rows.append([src, u, f"{s.pair_r_mean:+.3f}",
                             f"{s.pair_r_min:+.3f}", f"{s.top1_mean:.2f}",
                             f"{s.cid_mean:.3f}",
                             f"{s.rho_ridge:.3f}/{s.rho_gbm:.3f}/{s.rho_mlp:.3f}"])
        print(md(["源", "单元", "跨类 pair_r 均值", "最小", "top1 一致",
                  "CID", "ρ r/g/m"], rows))

        print("\n### T6 真实四源：单元选择的影响\n")
        rows = []
        for src in ["rad", "bra", "car", "ppg"]:
            s8 = R[(R.source == src) & (R.unit == "window8")]
            s3 = R[(R.source == src) & (R.unit == "causal3")]
            if len(s8) and len(s3):
                rows.append([src, f"{s3.iloc[0].pair_r_mean:+.3f}",
                             f"{s8.iloc[0].pair_r_mean:+.3f}",
                             f"{s3.iloc[0].pair_r_mean - s8.iloc[0].pair_r_mean:+.3f}",
                             f"{s3.iloc[0].cid_mean:.3f}",
                             f"{s8.iloc[0].cid_mean:.3f}"])
        print(md(["源", "causal3 pair_r", "window8 pair_r", "差",
                  "causal3 CID", "window8 CID"], rows))


if __name__ == "__main__":
    main()
