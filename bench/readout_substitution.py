# -*- coding: utf-8 -*-
"""同一数据集内的读出目标替换实验：因果链的最后一环。

已确立的事实
------------
1. 尺度对照（VitalDB，同一份数据、同一批划分、同一个模型，只改是否 min-max 归一化）：
   归一化后 KAR k=1 = 0.079、冲突 −0.179 ± 0.330（不稳）；
   原始尺度 KAR k=1 = 0.551、冲突 −0.606 ± 0.053（稳，与 PWDB 的 −0.657 相当）。
2. 跨 9 个设定：KAR k=1 水平与冲突强度 Pearson −0.830（p = 0.0056）；
   KAR k=1 水平与冲突的种子间不稳定度 Pearson −0.848（p = 0.0039）。

结论：准则之间"是否冲突"不是准则的固有性质，而是**读出目标可重建性**的性质。
当某个准则（如 KAR）退化到无法重建标签时，它与其它准则的"不一致"是噪声。

本实验：在**同一个真实数据集**内，用同一批波形、同一批划分、同一个模型，
只替换读出目标，检验冲突强度是否随目标的可重建性单调变化。

VitalDB 为载体，因为它的同一个波形集合可以配多个不同性质的目标：
  sbp_wave   段级收缩压（监护仪测量；幅度携带 66% 信息）
  wave_amp   波形自身的幅度（纯幅度目标）
  wave_shape 波形的形态（去均值后的形状，与幅度无关）
  morph      形态学特征之一（若本地有 pwfeat）
VitalDB 之外的 PWDB 也配多个目标（SBP_a / PWV_cf / AI_r 等真值），
可作为第二个载体。

用法
----
python bench/readout_substitution.py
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


def run_criteria(X, y, seed, tag, target_name):
    from law import model_factories
    FAC = model_factories()
    y = np.asarray(y, float)
    y = (y - y.mean()) / (y.std() + 1e-12)
    rs = np.random.RandomState(seed)
    ii = rs.permutation(len(y))
    ntr = int(0.8 * len(y))
    tr = ii[:ntr]
    te_mask = np.ones(len(y), bool)
    te_mask[tr] = False
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te_mask][:N_TEST], y[te_mask][:N_TEST]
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
        rows.append(dict(dataset=tag, target=target_name, seed=seed, rule=rname,
                         r2_base=r2_base, del_auc=del_auc, ins_auc=ins_auc,
                         roar1=roar[1], roar4=roar[4], kar1=kar[1], kar4=kar[4]))
    return rows


def amp_r2(X, y):
    pt = X.max(1) - X.min(1)
    A = np.column_stack([np.ones_like(pt), pt])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float(1 - r.var() / max(y.var(), 1e-12))


def vitaldb_targets():
    """VitalDB 同一批波形配多个性质不同的读出目标。"""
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
    X = np.vstack(Xs)
    sbp = np.concatenate(ys)

    # 归一化后的波形（形态目标用）
    Xn = (X - X.min(1, keepdims=True)) / (X.max(1, keepdims=True)
                                           - X.min(1, keepdims=True) + 1e-9)
    amp = X.max(1) - X.min(1)                     # 幅度目标
    shape = (X - X.mean(1, keepdims=True))        # 去均值形状（幅度无关）
    shape_energy = (shape ** 2).mean(1)           # 形状能量：与幅度无关但依赖形态
    return X, Xn, {
        "sbp_amp": (sbp, "段级收缩压（监护仪测得）"),
        "wave_amp": (amp, "波形自身的峰-谷幅度"),
        "wave_shape": (shape_energy, "波形的去均值形状能量"),
    }


def pwdb_targets():
    """PWDB 同一批波形配多个真值目标（形态学真值，幅度信息已移除）。"""
    import probe_what as PW
    X, T = PW.load("rad")
    cands = ["SBP_a", "DBP_a", "MBP_a", "PP_a", "PWV_cf", "AI_r"]
    out = {}
    for c in cands:
        if c in T.columns:
            v = T[c].values.astype(np.float64)
            if np.isfinite(v).all() and v.std() > 1e-9:
                out[f"pwdb_{c.lower()}"] = (v, f"PWDB {c}")
    return X, out


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = [0, 1, 2]
    all_rows = []

    Xv, Xvn, vtg = vitaldb_targets()
    print("=== VitalDB：同一批波形，替换读出目标 ===")
    # 两个尺度：归一化（幅度信息被移除）与原始（幅度信息保留）。
    # 二者合起来把 kar1 从 ~0.08 覆盖到 ~0.55，是"冲突强度 vs 可重建性"的关键对照。
    for scale, Xuse in [("norm", Xvn), ("raw", Xv)]:
        for name, (y, note) in vtg.items():
            for seed in seeds:
                t0 = time.time()
                rows = run_criteria(Xuse, y, seed, f"vitaldb_{scale}", name)
                all_rows += rows
                gg = pd.DataFrame(rows)
                from scipy.stats import pearsonr
                r = pearsonr(gg.del_auc.values, gg.kar1.values)[0]
                print(f"  {scale:<5s} {name:<14s} s{seed}  ampR2={amp_r2(Xuse, y):+.3f} "
                      f"kar1={gg.kar1.mean():+.3f} r2={gg.r2_base.mean():+.3f} "
                      f"r_del_kar={r:+.3f}  ({time.time()-t0:.0f}s)  [{note}]", flush=True)

    Xp, ptg = pwdb_targets()
    print("\n=== PWDB rad：同一批波形，替换读出目标（真值形态量）===")
    for name, (y, note) in list(ptg.items())[:4]:
        for seed in seeds:
            t0 = time.time()
            rows = run_criteria(Xp, y, seed, "pwdb_rad", name)
            all_rows += rows
            gg = pd.DataFrame(rows)
            from scipy.stats import pearsonr
            r = pearsonr(gg.del_auc.values, gg.kar1.values)[0]
            print(f"  {name:<14s} s{seed}  kar1={gg.kar1.mean():+.3f} "
                  f"r2={gg.r2_base.mean():+.3f} r_del_kar={r:+.3f}  "
                  f"({time.time()-t0:.0f}s)  [{note}]", flush=True)

    df = pd.DataFrame(all_rows)
    p = os.path.join(OUT, "readout_substitution.csv")
    df.to_csv(p, index=False)
    print(f"\n已写入 {p}（{len(df)} 行）")

    from scipy.stats import pearsonr
    print("\n=== 汇总（按 数据集×目标）===")
    out = []
    for (ds, tg), gg in df.groupby(["dataset", "target"]):
        rs = [pearsonr(g.del_auc.values, g.kar1.values)[0]
              for _, g in gg.groupby("seed")]
        ks = gg.groupby("seed").kar1.mean()
        out.append(dict(dataset=ds, target=tg, kar1=ks.mean(),
                        r=np.mean(rs), r_sd=np.std(rs, ddof=1),
                        n_neg=sum(x < 0 for x in rs)))
    O = pd.DataFrame(out).sort_values(["dataset", "kar1"])
    print(O.round(3).to_string(index=False))
    with open(os.path.join(OUT, "readout_substitution_summary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(O.to_dict("records"), fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
