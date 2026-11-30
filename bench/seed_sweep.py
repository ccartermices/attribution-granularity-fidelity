# -*- coding: utf-8 -*-
"""真实数据实验的跨 seed 稳健性扫描。

为什么必须做
------------
论文里真实数据部分全部用 seed 0：训练/验证划分、背景样本、Shapley 蒙特卡洛背景、
模型初始化都绑在同一个种子上。顶刊审稿必问"结论是否依赖这一组随机性"。
本脚本把同一批实验在多个种子上重跑，报告每个关键量的跨 seed 均值与标准差，
并检验主结论（准则之间的负相关、随机化的饱和、准则跨通道区分力）在所有种子上
是否同号同量级。

三个环节都跑
------------
faith_baselines   现成忠实度判据对照（del/ins/ROAR/KAR/randomization）——最慢
                  （每条规则要重训 4 次模型），是审稿最关心的那张表
bound_real        真实数据上的划分一致性（pair_r / top1 / eff_units）
bench_real_audit  真实数据审计（跨假设类一致性 + 因果参数划分对照）

用法
----
python bench/seed_sweep.py --seeds 0,1,2,3,4 --skip-faith   # 先跑快的
python bench/seed_sweep.py --seeds 0,1,2,3,4                  # 全跑
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
SWEEP = os.path.join(DATA, "seed_sweep")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def run_bound_real(seed):
    """真实数据划分一致性：boundaries.run_real 已参数化 seed。"""
    import boundaries as B
    out = os.path.join(SWEEP, f"bound_real_seed{seed}.csv")
    B.run_real(out_csv=out, seed=seed)
    return out


def run_real_audit(seed):
    """真实数据审计：real_audit.main 已参数化 seed。"""
    import real_audit as RA
    out = os.path.join(SWEEP, f"bench_real_audit_seed{seed}.csv")
    RA.main(seed=seed, out_csv=out)
    return out


def run_faith_baselines(seed):
    """现成判据对照：faith_baselines.run_src 已支持 seed 参数。"""
    from law import model_factories
    import faith_baselines as FB
    FAC = model_factories()
    rows = []
    for src in ("rad", "bra", "car", "ppg"):
        rows += FB.run_src(src, FAC["mlp"], seed=seed)
    out = os.path.join(SWEEP, f"faith_baselines_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"已写入 {out}", flush=True)
    return out


def summarize(seeds, ran_faith):
    """把各 seed 的结果汇总成"均值 ± 标准差"表。"""
    summary = {}

    # ---- bound_real：按规则聚合 pair_r / top1 / eff_units
    frames = []
    for sd in seeds:
        p = os.path.join(SWEEP, f"bound_real_seed{sd}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["seed"] = sd
            frames.append(d)
    if frames:
        allb = pd.concat(frames)
        g = allb.groupby("rule")[["pair_r_mean", "top1_mean", "eff_units"]]
        summary["bound_real"] = {
            "per_rule": {r: {c: [float(g.agg(['mean', 'std']).loc[r, (c, 'mean')]),
                                float(g.agg(['mean', 'std']).loc[r, (c, 'std')])]
                              for c in ["pair_r_mean", "top1_mean", "eff_units"]}
                         for r in g.mean().index},
            "n_seeds": int(allb.seed.nunique()),
        }
        # 跨 seed 的最大漂移：同一规则同一通道的最坏 sd
        worst = 0.0
        for (rule, src), gg in allb.groupby(["rule", "source"]):
            for c in ["pair_r_mean", "top1_mean", "eff_units"]:
                worst = max(worst, float(gg[c].std()))
        summary["bound_real"]["worst_cell_sd"] = worst

    # ---- bench_real_audit
    frames = []
    for sd in seeds:
        p = os.path.join(SWEEP, f"bench_real_audit_seed{sd}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["seed"] = sd
            frames.append(d)
    if frames:
        alla = pd.concat(frames)
        cols = ["pair_r_mean", "pair_r_min", "top1_mean", "cid_mean",
                "rho_ridge", "rho_gbm", "rho_mlp"]
        stats = alla[cols].agg(["mean", "std"])
        summary["real_audit"] = {
            "overall": {c: [float(stats.loc["mean", c]), float(stats.loc["std", c])]
                        for c in cols},
            "n_seeds": int(alla.seed.nunique()),
            "by_source": {},
        }
        for src, gg in alla.groupby("source"):
            st = gg[cols].agg(["mean", "std"])
            summary["real_audit"]["by_source"][src] = {
                c: [float(st.loc["mean", c]), float(st.loc["std", c])] for c in cols}

    # ---- faith_baselines
    if ran_faith:
        frames = []
        for sd in seeds:
            p = os.path.join(SWEEP, f"faith_baselines_seed{sd}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p)
                d["seed"] = sd
                frames.append(d)
        if frames:
            allf = pd.concat(frames)
            crit = ["del_auc", "ins_auc", "roar1", "roar4", "kar1", "kar4", "rand_r"]
            summary["faith"] = {
                "n_seeds": int(allf.seed.nunique()),
                "by_source": {},
                "by_criterion": {},
            }
            for src, gg in allf.groupby("source"):
                summary["faith"]["by_source"][src] = {
                    c: [float(gg[c].mean()), float(gg[c].std())] for c in crit}
            for c in crit:
                summary["faith"]["by_criterion"][c] = {
                    "mean": float(allf[c].mean()),
                    "sd": float(allf[c].std()),
                    "min": float(allf[c].min()),
                    "max": float(allf[c].max()),
                }
            # 主结论 1：randomization 在每个 seed 上都饱和（>= 0.95）
            rand_ok = allf[allf.rand_r >= 0.95]
            summary["faith"]["randomization_saturated_all_seeds"] = {
                "n_cells": int(len(allf)),
                "n_saturated": int(len(rand_ok)),
                "min_rand_r": float(allf.rand_r.min()),
                "max_rand_r": float(allf.rand_r.max()),
            }
            # 主结论 2：deletion AUC 与 KAR k=1 在通道内负相关，且各 seed 同号
            from scipy.stats import pearsonr
            per_seed = []
            for sd, gg in allf.groupby("seed"):
                cors = []
                for src, g2 in gg.groupby("source"):
                    if len(g2) >= 3:
                        cors.append(pearsonr(g2.del_auc, g2.kar1)[0])
                if cors:
                    per_seed.append({"seed": int(sd), "mean_r": float(np.mean(cors)),
                                     "all_negative": bool(all(c < 0 for c in cors)),
                                     "n_negative": int(sum(c < 0 for c in cors)),
                                     "n_channels": len(cors)})
            summary["faith"]["del_vs_kar1_per_seed"] = per_seed

    out = os.path.join(SWEEP, "seed_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--skip-faith", action="store_true",
                    help="跳过最慢的现成判据对照")
    ap.add_argument("--skip-bound", action="store_true")
    ap.add_argument("--skip-audit", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]

    os.makedirs(SWEEP, exist_ok=True)
    for sd in seeds:
        if not a.skip_bound:
            t = time.time()
            print(f"\n########## bound_real seed={sd} ##########", flush=True)
            run_bound_real(sd)
            print(f"  用时 {time.time()-t:.0f}s", flush=True)
        if not a.skip_audit:
            t = time.time()
            print(f"\n########## real_audit seed={sd} ##########", flush=True)
            run_real_audit(sd)
            print(f"  用时 {time.time()-t:.0f}s", flush=True)
        if not a.skip_faith:
            t = time.time()
            print(f"\n########## faith_baselines seed={sd} ##########", flush=True)
            run_faith_baselines(sd)
            print(f"  用时 {time.time()-t:.0f}s", flush=True)

    s = summarize(seeds, not a.skip_faith)
    print("\n===== 跨 seed 汇总 =====")
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
