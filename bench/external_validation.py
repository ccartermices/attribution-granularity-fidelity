# -*- coding: utf-8 -*-
"""外部数据集上的准则验证：论文主张「现成忠实度准则互不一致、randomization 饱和」
在 PWDB 之外的数据集上是否复现。

两个外部源，各有明确的数据处理理由
--------------------------------------
VitalDB（主源，术中动脉压，2052 波形 / 98 病例）
    标签 sbp_wave 直接由该段动脉压波形测得（收缩压 = 波形峰值），与波形是
    真实生理关系而非派生量：峰-谷 vs sbp 的相关 0.816、差值非零无系统偏置。
    波形逐搏、标签逐段，按 caseid 对齐后取该段的血压。

MIMIC-BP（辅源，ICU 动脉压，12750 波形 / 425 患者）
    该数据集的 pp_mmHg 与波形峰-谷**完全相等**（max|diff| = 0.0000，振幅即标签），
    直接用作读出目标会让模型从振幅还原标签，准则测试退化。
    mbp_mmHg 与 pp 相关仅 0.189，是独立测量，但谷值可解释其 96%（R² = 0.960），
    残差 std 2.57 mmHg 且与谷值/峰谷相关为 0.0000。
    因此目标取 **mbp 对 [1, 谷值, 峰-谷] 线性回归后的残差**：振幅信息被剥离，
    模型必须依赖波形形态。可预测性检验：ridge R² 0.68、mlp 0.82、gbm 0.92，
    远高于原始 mbp（ridge 0.10、gbm 0.53），任务非平凡。

不做什么（及原因）
------------------
不做"对齐划分 vs 窗口划分"的跨模型类一致性对照：该对照依赖因果机制量 (r,d,w)
与读出目标之间存在信息通道（PWDB 上 SBP_a vs phi_r 相关 0.454）。VitalDB 与
MIMIC 的动脉压波形形态学不同（phi 与 sbp 相关仅 0.018），该对照在外部源上
没有可检验的"对齐"版本，硬做会得到无意义的对照。本脚本因此只测**不依赖
机制量对齐**的两条主张：准则是否互不一致、randomization 是否饱和。

用法
----
python bench/external_validation.py --source vitaldb --seeds 0,1,2,3,4
python bench/external_validation.py --source mimic --seeds 0,1,2,3,4
python bench/external_validation.py --source all --seeds 0,1,2,3,4
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "external")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import boundaries as B          # noqa: E402
import faith_baselines as FB    # noqa: E402

N_TEST = 300
N_BG = 10
KS_ROAR = (1, 4)


# ---------------------------------------------------------------- 数据装载
def load_vitaldb():
    """VitalDB：术中动脉压波形 + 段级收缩压。

    波形逐搏（part*_cyc.npz），标签逐段（part*_feat.csv），按 caseid 对齐。
    归一化口径与 PWDB 一致（逐周期 min-max，见 probe_what.load）。
    """
    Xs, ys, srcs = [], [], []
    for cyc_f in sorted(glob.glob(os.path.join(DATA, "vitaldb", "part*_cyc.npz"))):
        part = os.path.basename(cyc_f).split("_")[0]
        feat_f = os.path.join(DATA, "vitaldb", f"{part}_feat.csv")
        if not os.path.exists(feat_f):
            continue
        z = np.load(cyc_f, allow_pickle=True)
        X = z["X"].astype(np.float64)
        cid = z["caseid"]
        f = pd.read_csv(feat_f)
        m = f.groupby("caseid").agg(sbp=("sbp_wave", "first"))
        sbp = pd.to_numeric(m.reindex(cid)["sbp"], errors="coerce").values
        ok = np.isfinite(sbp)
        if ok.sum() < 50:
            continue
        X, sbp = X[ok], sbp[ok]
        X = (X - X.min(1, keepdims=True)) / (X.max(1, keepdims=True)
                                             - X.min(1, keepdims=True) + 1e-9)
        Xs.append(X)
        ys.append(sbp)
        srcs.append(np.full(len(X), "vdb_" + part))
    if not Xs:
        return None
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    src = np.concatenate(srcs)
    return X, y, src


def load_mimic():
    """MIMIC-BP：ICU 动脉压波形 + mbp 的振幅剥离残差。

    目标 = mbp 对 [1, 谷值, 峰-谷] 线性回归的残差（去掉振幅捷径）。
    """
    z = np.load(os.path.join(DATA, "mimicbp_cycles.npz"), allow_pickle=True)
    X = z["X"].astype(np.float64)
    f = pd.read_csv(os.path.join(DATA, "mimicbp_features.csv"))
    mbp = pd.to_numeric(f["mbp_mmHg"], errors="coerce").values
    ok = np.isfinite(mbp)
    X, mbp = X[ok], mbp[ok]
    pk = X.max(1)
    tr = X.min(1)
    pt = pk - tr
    A = np.column_stack([np.ones_like(tr), tr, pt])
    coef, *_ = np.linalg.lstsq(A, mbp, rcond=None)
    y = mbp - A @ coef
    X = (X - X.min(1, keepdims=True)) / (X.max(1, keepdims=True)
                                         - X.min(1, keepdims=True) + 1e-9)
    src = np.full(len(X), "mimic")
    return X, y, src


LOADERS = {"vitaldb": load_vitaldb, "mimic": load_mimic}


# ---------------------------------------------------------------- 主流程
def run_source(name, seed):
    """在给定外部源上复刻 faith_baselines.run_src 的全流程。"""
    from law import model_factories
    FAC = model_factories()

    X, y_raw, src = LOADERS[name]()
    y = (y_raw - y_raw.mean()) / y_raw.std()
    rs = np.random.RandomState(seed)
    ii = rs.permutation(len(y))
    tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te][:N_TEST], y[te][:N_TEST]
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

        dele = [pred(FB.occlude(Xte, edges, list(order[:j]), base))
                for j in range(1, 9)]
        del_auc = FB.curve_auc(dele, f_all, f_occ_all, 8)

        ins = [pred(FB.restore(occ_all, Xte, edges, list(order[:j])))
               for j in range(1, 9)]
        ins_auc = FB.curve_auc(ins, f_all, f_occ_all, 8)

        roar, kar = {}, {}
        for k in KS_ROAR:
            top = list(order[:k])
            mo = FAC["mlp"](FB.occlude(Xtr, edges, top, base),
                            ytr)
            roar[k] = r2_base - FB.r2(yte, mo(FB.occlude(Xte, edges, top, base)))
            rest = [i for i in range(8) if i not in top]
            mk = FAC["mlp"](FB.occlude(Xtr, edges, rest, base), ytr)
            kar[k] = FB.r2(yte, mk(FB.occlude(Xte, edges, rest, base)))

        pred2 = FB.make_mlp(seed + 7919)(Xtr, ytr)
        v2 = B.partition_v({"m": pred2}, Xte, Xbg, edges, n_bg=N_BG, seed=seed)
        phi2 = B.sv_from_v(v2["m"], 8)
        from scipy.stats import pearsonr
        rand_r = float(pearsonr(phi.ravel(), phi2.ravel())[0])

        rows.append(dict(source=name, seed=seed, rule=rname, r2_base=r2_base,
                         del_auc=del_auc, ins_auc=ins_auc,
                         roar1=roar[1], roar4=roar[4], kar1=kar[1], kar4=kar[4],
                         rand_r=rand_r, eff=B.eff_units(phi)))
        print(f"  [{name} s{seed}] {rname:<11s} del={del_auc:+.3f} ins={ins_auc:+.3f} "
              f"roar1={roar[1]:+.3f} kar1={kar[1]:+.3f} rand_r={rand_r:+.3f}",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all",
                    choices=["vitaldb", "mimic", "all"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    os.makedirs(OUT, exist_ok=True)

    srcs = list(LOADERS) if a.source == "all" else [a.source]
    all_rows = []
    for name in srcs:
        for sd in seeds:
            t0 = time.time()
            print(f"\n### {name} seed={sd} ###", flush=True)
            all_rows += run_source(name, sd)
            print(f"  [{name} s{sd}] {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(all_rows)
    p = os.path.join(OUT, f"external_criteria_{a.source}.csv")
    df.to_csv(p, index=False)
    print(f"\n已写入 {p}  ({len(df)} 行)")

    # ---- 汇总：两条主张
    print("\n===== 外部验证汇总 =====")
    for name, g in df.groupby("source"):
        print(f"\n--- {name}（{g.seed.nunique()} 个种子）---")
        for c in ["del_auc", "ins_auc", "roar1", "roar4", "kar1", "kar4", "rand_r"]:
            per_seed = g.groupby("seed")[c].mean()
            print(f"  {c:<8s} 均值 {per_seed.mean():.3f} ± {per_seed.std(ddof=1):.3f}"
                  f"   逐种子 " + " ".join(f"{v:.3f}" for v in per_seed.values))
        # 主张 1：randomization 饱和
        sat = (g.rand_r >= 0.95).mean()
        print(f"  randomization: 范围 [{g.rand_r.min():.3f}, {g.rand_r.max():.3f}]，"
              f"≥0.95 的比例 {100*sat:.1f}%")
        # 主张 2：deletion vs KAR k=1 的相关
        # 口径与 PWDB 一致：同一源内、跨 20 条划分算相关。
        # 外部源只有一个 source，故按"划分两两配对"求相关（每条划分给出一对
        # (del_auc, kar1)，跨划分求 Pearson 相关），等价于 PWDB 的通道内相关。
        from scipy.stats import pearsonr
        rows = []
        for sd, gg in g.groupby("seed"):
            if len(gg) < 3:
                continue
            r = pearsonr(gg.del_auc.values, gg.kar1.values)[0]
            rows.append((sd, float(r)))
        for sd, r in rows:
            print(f"  seed {sd}: del vs KAR k=1 相关 r={r:+.3f}（跨 {len(g)} 条划分）")


if __name__ == "__main__":
    main()
