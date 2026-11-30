# -*- coding: utf-8 -*-
"""决定性检验：尺度处理如何改变准则冲突。

诊断
----
三个数据集上准则冲突强度差异很大：
  PWDB（4 通道）      del~KAR k=1 相关 −0.657（强冲突）
  VitalDB             −0.147（弱）
  MIMIC-BP            −0.208（弱）

同时发现：VitalDB 的原始动脉压波形**携带绝对压力幅度**（峰值−谷值对 sbp 的
线性 R² = 0.66），而 PWDB 的波形是 min-max 归一化的（幅度信息已被移除，
SBP_a 必然来自形态）。

假设 H：冲突强度由 **KAR 能否重建标签** 决定。
  · PWDB：标签来自形态，归一化后仍可从形态重建（kar1 = 0.41–0.58）→ KAR 有效
  · VitalDB（归一化后跑）：标签主要来自幅度，而幅度已被归一化移除
    （振幅解释率 R² 从 0.66 掉到 0.008）→ KAR 无法重建（kar1 = 0.089）→ KAR 失效

若 H 成立，则**取消 VitalDB 的归一化**（让幅度信息回到波形里）后：
  kar1 应大幅上升，del~KAR 冲突应回到 PWDB 的强度。

这是一个真正的对照实验：同一份数据、同一批划分、同一个模型，只改预处理的一步。

用法
----
python bench/external_scale_control.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "readout_locality")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import boundaries as B          # noqa: E402
import faith_baselines as FB    # noqa: E402

N_TEST = 300
N_BG = 10


def amp_r2(X, y):
    """标签被波形振幅（峰值−谷值）线性解释的 R²。"""
    pt = X.max(1) - X.min(1)
    A = np.column_stack([np.ones_like(pt), pt])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float(1 - r.var() / max(y.var(), 1e-12))


def load_vitaldb_raw():
    """VitalDB 原始尺度（不归一化）：保留绝对压力幅度。"""
    import glob
    Xs, ys = [], []
    for cf in sorted(glob.glob(os.path.join(DATA, "vitaldb", "part*_cyc.npz"))):
        part = os.path.basename(cf).split("_")[0]
        ff = os.path.join(DATA, "vitaldb", f"{part}_feat.csv")
        if not os.path.exists(ff):
            continue
        z = np.load(cf, allow_pickle=True)
        X = z["X"].astype(np.float64)
        cid = z["caseid"]
        f = pd.read_csv(ff)
        m = f.groupby("caseid").agg(sbp=("sbp_wave", "first"))
        sbp = pd.to_numeric(m.reindex(cid)["sbp"], errors="coerce").values
        ok = np.isfinite(sbp)
        if ok.sum() < 50:
            continue
        Xs.append(X[ok])
        ys.append(sbp[ok])
    return np.vstack(Xs), np.concatenate(ys)


def load_mimic_raw():
    """MIMIC 原始尺度（不归一化）。目标仍用 mbp 的振幅剥离残差，
    但波形保留原始振幅——这样"振幅是否携带标签信息"这条通道被打开。"""
    z = np.load(os.path.join(DATA, "mimicbp_cycles.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    f = pd.read_csv(os.path.join(DATA, "mimicbp_features.csv"))
    mbp = pd.to_numeric(f["mbp_mmHg"], errors="coerce").values
    ok = np.isfinite(mbp)
    X, mbp = X[ok], mbp[ok]
    return X, mbp


def run_criteria(X, y, seed, tag):
    from law import model_factories
    FAC = model_factories()
    y = (y - y.mean()) / y.std()
    rs = np.random.RandomState(seed)
    ii = rs.permutation(len(y))
    ntr = int(0.8 * len(y))
    tr = ii[:ntr]
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[~np.isin(np.arange(len(y)), tr)][:N_TEST], y[~np.isin(np.arange(len(y)), tr)][:N_TEST]
    Xbg = Xtr[:32]
    base = Xtr.mean(0)
    pred = FAC["mlp"](Xtr, ytr)
    r2_base = FB.r2(yte, pred(Xte))
    rules = B.build_rules(8, Xtr, with_global=True)

    rows = []
    for rname, edges in rules.items():
        v = B.partition_v({"m": pred}, Xte, Xbg, edges, n_bg=N_BG, seed=seed)
        phi = B.sv_from_v(v["m"], 8)
        order = np.argsort(-np.abs(phi).mean(0))
        f_all = pred(Xte)
        occ_all = FB.occlude(Xte, edges, list(range(8)), base)
        f_occ_all = pred(occ_all)
        dele = [pred(FB.occlude(Xte, edges, list(order[:j]), base)) for j in range(1, 9)]
        del_auc = FB.curve_auc(dele, f_all, f_occ_all, 8)
        ins = [pred(FB.restore(occ_all, Xte, edges, list(order[:j]))) for j in range(1, 9)]
        ins_auc = FB.curve_auc(ins, f_all, f_occ_all, 8)
        roar, kar = {}, {}
        for k in (1, 4):
            top = list(order[:k])
            mo = FAC["mlp"](FB.occlude(Xtr, edges, top, base), ytr)
            roar[k] = r2_base - FB.r2(yte, mo(FB.occlude(Xte, edges, top, base)))
            rest = [i for i in range(8) if i not in top]
            mk = FAC["mlp"](FB.occlude(Xtr, edges, rest, base), ytr)
            kar[k] = FB.r2(yte, mk(FB.occlude(Xte, edges, rest, base)))
        rows.append(dict(tag=tag, seed=seed, rule=rname, r2_base=r2_base,
                         del_auc=del_auc, ins_auc=ins_auc,
                         roar1=roar[1], roar4=roar[4], kar1=kar[1], kar4=kar[4]))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = [0, 1, 2]
    all_rows = []

    # ---- VitalDB：归一化 vs 原始
    Xv_raw, yv = load_vitaldb_raw()
    Xv_norm = (Xv_raw - Xv_raw.min(1, keepdims=True)) / (Xv_raw.max(1, keepdims=True)
                                                          - Xv_raw.min(1, keepdims=True) + 1e-9)
    for seed in seeds:
        for tag, X in [("vitaldb_norm", Xv_norm), ("vitaldb_raw", Xv_raw)]:
            t0 = time.time()
            rows = run_criteria(X, yv, seed, tag)
            all_rows += rows
            gg = pd.DataFrame(rows)
            from scipy.stats import pearsonr
            r = pearsonr(gg.del_auc.values, gg.kar1.values)[0]
            print(f"  {tag:<14s} s{seed}  ampR2={amp_r2(X, (yv-yv.mean())/yv.std()):.3f} "
                  f"kar1={gg.kar1.mean():+.3f} del={gg.del_auc.mean():+.3f} "
                  f"r2={gg.r2_base.mean():+.3f}  r_del_kar={r:+.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # ---- MIMIC：原始尺度（保留振幅）+ 残差目标
    Xm_raw, mbp = load_mimic_raw()
    pk = Xm_raw.max(1)
    tr = Xm_raw.min(1)
    pt = pk - tr
    A = np.column_stack([np.ones_like(tr), tr, pt])
    coef, *_ = np.linalg.lstsq(A, mbp, rcond=None)
    ym = mbp - A @ coef
    for seed in seeds:
        t0 = time.time()
        rows = run_criteria(Xm_raw, ym, seed, "mimic_raw")
        all_rows += rows
        gg = pd.DataFrame(rows)
        from scipy.stats import pearsonr
        r = pearsonr(gg.del_auc.values, gg.kar1.values)[0]
        print(f"  {'mimic_raw':<14s} s{seed}  "
              f"ampR2={amp_r2(Xm_raw, (ym-ym.mean())/ym.std()):.3f} "
              f"kar1={gg.kar1.mean():+.3f} del={gg.del_auc.mean():+.3f} "
              f"r2={gg.r2_base.mean():+.3f}  r_del_kar={r:+.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    p = os.path.join(OUT, "scale_control.csv")
    df.to_csv(p, index=False)
    print(f"\n已写入 {p}（{len(df)} 行）")

    from scipy.stats import pearsonr
    print("\n=== 汇总 ===")
    for tag, gg in df.groupby("tag"):
        rs = [pearsonr(g.del_auc.values, g.kar1.values)[0]
              for _, g in gg.groupby("seed")]
        ps = gg.groupby("seed").kar1.mean()
        print(f"  {tag:<14s} kar1={ps.mean():+.3f}  del~kar1 r={np.mean(rs):+.3f} "
              f"± {np.std(rs, ddof=1):.3f}  ({sum(x < 0 for x in rs)}/{len(rs)} 种子负)")


if __name__ == "__main__":
    main()
