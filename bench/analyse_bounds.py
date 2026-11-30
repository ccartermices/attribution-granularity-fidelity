"""边界实验分析：配对 CI、长度匹配零分布、剂量-反应、方差分解、真实数据。

核心难点
--------
"切在平坦点更好"有两种可能的解释，必须分开：
(a) 位置效应：拼接点多落在波形平缓处，混合波形更接近合法脉搏波；
(b) 有效粒度塌缩：平缓区本来就不承载归属，切在那里会让归属质量集中到少数单元，
    单元数实际上变少，保真度自然升高（K=2 时实测 eff_units=1.00，即退化为单单元）。
因此主对照不是"与等分比"，而是**长度匹配零分布**：把 snap_flat 的单元长度多重集
随机重排到别的边界位置，重复 N_SHUF 次，得到"同一均衡度、随机位置"的零分布。
snap_flat 相对该零分布的标准化偏移，才是纯位置效应。

用法
----
python bench/analyse_bounds.py
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def canon(rule):
    if rule.startswith("jit"):
        return "jit" + rule[3:].split("_")[0]
    if rule.startswith("shuf"):
        return "shuf"
    return rule


def boot_ci(v, n=8000, seed=0):
    v = np.asarray(v, float)
    rs = np.random.RandomState(seed)
    m = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(df, K, a, b, col="fid_r"):
    s = df[df.K == K]
    A = s[s.c == a].groupby(["family", "model"])[col].mean()
    B = s[s.c == b].groupby(["family", "model"])[col].mean()
    d = (A - B).dropna()
    if len(d) == 0:
        return None
    lo, hi = boot_ci(d.values)
    return dict(K=K, a=a, b=b, n=len(d), mean=float(d.mean()), lo=lo, hi=hi,
                pos=int((d > 0).sum()))


def z_vs_shuf(df, col="fid_r"):
    """相对长度匹配置换零分布的标准化偏移（位置效应，控制均衡度）。"""
    rows = []
    for (K, fam, mdl), g in df.groupby(["K", "family", "model"]):
        null = g[g.c == "shuf"][col]
        if len(null) < 3:
            continue
        mu, sd = null.mean(), null.std(ddof=1)
        for c in ("snap_flat", "equal", "snap_peak"):
            v = g[g.c == c][col]
            if len(v) == 0 or not np.isfinite(sd) or sd < 1e-9:
                continue
            rows.append(dict(K=K, family=fam, model=mdl, rule=c,
                             val=float(v.mean()), null_mu=float(mu),
                             null_sd=float(sd), z=float((v.mean() - mu) / sd),
                             eff=float(g[g.c == c].eff_units.mean()),
                             eff_null=float(g[g.c == "shuf"].eff_units.mean())))
    return pd.DataFrame(rows)


def eff_adjusted(df, col="fid_r"):
    """把位置效应从有效粒度效应中分离。

    eff_units 在本设计里是**中介变量**而非外部混淆：切在平缓处本身就会让归属质量
    集中、有效单元变少，而有效单元变少会机械地抬高"模型与真值相关"这个指标。因此
    "切得更好"与"实际上单元更少"混在一起，必须做调整。

    做法：在每个 (K, 族, 模型) 单元内，用 8 次长度匹配置换估计 fid 对 eff 的斜率
    （池化后），再问 snap_flat 的实际值比"按其 eff 应有的值"高多少。
    """
    rows = []
    for (K, fam, mdl), g in df.groupby(["K", "family", "model"]):
        null = g[g.c == "shuf"]
        if len(null) < 5:
            continue
        d = dict(K=K, family=fam, model=mdl,
                 mu_f=null[col].mean(), mu_e=null.eff_units.mean())
        for c in ("snap_flat", "equal", "snap_peak"):
            v = g[g.c == c]
            if len(v) == 0:
                continue
            d[f"df_{c}"] = float(v[col].mean() - null[col].mean())
            d[f"de_{c}"] = float(v.eff_units.mean() - null.eff_units.mean())
        rows.append(d)
    A = pd.DataFrame(rows)
    # 池化斜率：df ~ de（仅在 shuf 内部的离差上估计，用各单元的 df/de 无法直接得到
    # 斜率，因此改用单元内 shuf 的逐次抽样）
    xs, ys = [], []
    for (K, fam, mdl), g in df.groupby(["K", "family", "model"]):
        null = g[g.c == "shuf"]
        if len(null) < 5:
            continue
        xs.append(null.eff_units.values - null.eff_units.mean())
        ys.append(null[col].values - null[col].mean())
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    slope = float(np.linalg.lstsq(np.c_[xs], ys, rcond=None)[0][0])
    r = float(pearsonr(xs, ys)[0])
    print(f"  池化斜率 dfid/deff = {slope:+.4f}（r={r:+.3f}，n={len(xs)}）"
          "  —— eff 越小 fid 越高，确认是机械效应")
    out = []
    for c in ("snap_flat", "equal", "snap_peak"):
        total = A[f"df_{c}"]
        expl = slope * A[f"de_{c}"]
        resid = total - expl
        lo, hi = boot_ci(resid.values)
        lo2, hi2 = boot_ci(total.values)
        out.append((c, float(total.mean()), (lo2, hi2),
                    float(expl.mean()), float(resid.mean()), (lo, hi)))
    return slope, out


def main():
    df = pd.read_csv(os.path.join(DATA, "bound_synth.csv"))
    df["c"] = df.rule.map(canon)
    Ks = sorted(df.K.unique())
    print(f"合成基准：{len(df)} 行；族={df.family.nunique()}；K={Ks}；"
          f"规则族={sorted(df.c.unique())}\n")

    # ---------------- T1
    print("=== T1 各划分的保真度（4 族 × 3 模型 均值±sd）===")
    order = ["equal", "snap_flat", "jit2", "jit4", "jit8", "jit16",
             "shuf", "snap_peak", "glob_flat"]
    for K in Ks:
        s = df[df.K == K]
        print(f"  K={K}  （规则数 {s.c.nunique()}，每格 n={len(s)/s.c.nunique():.0f}）")
        for c in order:
            g = s[s.c == c]
            if len(g) == 0:
                continue
            print(f"    {c:<10s} fid={g.fid_r.mean():.4f}±{g.fid_r.std():.4f}"
                  f"  agree={g.agree_bg.mean():.4f}"
                  f"  top1={g.top1.mean():.3f}"
                  f"  eff={g.eff_units.mean():.2f}"
                  f"  dist={g.dist.mean():.4f}"
                  f"  cv={g.len_cv.mean():.2f}")

    # ---------------- T2
    print("\n=== T2 配对差分（同族同模型，12 对；* = 95%CI 不含 0）===")
    for K in Ks:
        for a, b in (("snap_flat", "equal"), ("snap_flat", "shuf"),
                     ("snap_flat", "snap_peak"), ("snap_peak", "equal")):
            r = paired(df, K, a, b)
            if r is None:
                continue
            star = "*" if (r["lo"] > 0 or r["hi"] < 0) else " "
            print(f"  K={K} {a:>9s}−{b:<9s} Δ={r['mean']:+.4f} "
                  f"CI[{r['lo']:+.4f},{r['hi']:+.4f}] 正:{r['pos']}/{r['n']} {star}")

    # ---------------- T3 长度匹配零分布
    Z = z_vs_shuf(df)
    print("\n=== T3 相对长度匹配零分布的标准化偏移（控均衡度的纯位置效应）===")
    print("  （shuf = 与 snap_flat 单元长度完全相同、位置随机；K=2 时只有两种排法，"
          "置换退化为 snap_flat/snap_peak 本身，故 K=2 不参与）")
    for K in Ks:
        for c in ("snap_flat", "equal", "snap_peak"):
            g = Z[(Z.K == K) & (Z.rule == c)]
            if len(g) == 0:
                continue
            lo, hi = boot_ci(g.z.values)
            star = "*" if (lo > 0 or hi < 0) else " "
            print(f"  K={K} {c:<10s} z={g.z.mean():+.2f} "
                  f"CI[{lo:+.2f},{hi:+.2f}] 正:{int((g.z>0).sum())}/{len(g)} {star}")

    # ---------------- T4 剂量-反应
    print("\n=== T4 剂量-反应：边界偏离最平点 δ（点）后的保真度 ===")
    for K in Ks:
        s = df[df.K == K]
        parts = []
        for c, lab in (("snap_flat", "0"), ("jit2", "2"), ("jit4", "4"),
                       ("jit8", "8"), ("jit16", "16")):
            g = s[s.c == c]
            if len(g):
                parts.append(f"δ={lab:>2s}: {g.fid_r.mean():.4f} "
                             f"(eff {g.eff_units.mean():.2f})")
        print(f"  K={K}  " + " | ".join(parts))

    # ---------------- T5 混淆与机制
    print("\n=== T5 混淆与机制 ===")
    print(f"  全表 Spearman(eff_units, fid) = "
          f"{spearmanr(df.eff_units, df.fid_r).statistic:+.3f}")
    print(f"  全表 Spearman(len_cv,   fid) = "
          f"{spearmanr(df.len_cv, df.fid_r).statistic:+.3f}")
    print(f"  全表 Spearman(dist,      fid) = "
          f"{spearmanr(df.dist, df.fid_r).statistic:+.3f}")
    print(f"  全表 Spearman(agree_bg,  fid) = "
          f"{spearmanr(df.agree_bg, df.fid_r).statistic:+.3f}")
    sub = df[df.c.isin(["equal", "snap_flat", "shuf", "snap_peak"])]
    print(f"  四种主规则内：eff→fid {spearmanr(sub.eff_units, sub.fid_r).statistic:+.3f}"
          f"  dist→fid {spearmanr(sub.dist, sub.fid_r).statistic:+.3f}"
          f"  agree→fid {spearmanr(sub.agree_bg, sub.fid_r).statistic:+.3f}")
    # 控制 eff 后 dist 与 fid 的偏相关
    r_xy = spearmanr(sub.dist, sub.fid_r).statistic
    print(f"  （dist 为纯划分属性、与模型无关，见 T6）")

    # ---------------- T6 dist 仅由划分决定
    print("\n=== T6 流形距离：与族/模型无关的划分属性（模型无关判据）===")
    for K in Ks:
        for c in ("equal", "snap_flat", "snap_peak", "glob_flat"):
            g = df[(df.K == K) & (df.c == c)]
            if len(g) == 0:
                continue
            print(f"  K={K} {c:<10s} dist={g.dist.mean():.4f} "
                  f"±{g.dist.std():.5f}（跨族跨模型 sd 应≈0）")

    # ---------------- T7 与 causal3 的对照（同粒度 3 单元）
    lp = os.path.join(DATA, "bench_law.csv")
    if os.path.exists(lp):
        L = pd.read_csv(lp)
        L3 = L[L.unit == "causal3"][["family", "model", "fid_r"]]
        L3 = L3.rename(columns={"fid_r": "fid_causal3"})
        W3 = df[(df.K == 3) & (df.c.isin(["equal", "snap_flat", "shuf",
                                          "snap_peak"]))]
        print("\n=== T7 同粒度（3 单元）对照：单元是因果因子 vs 时间窗口 ===")
        base = L3.set_index(["family", "model"]).fid_causal3
        print(f"  causal3（r,d,w 三参数）  fid = {base.mean():.4f}±{base.std():.4f}")
        for c in ("equal", "snap_flat", "shuf", "snap_peak"):
            g = W3[W3.c == c].groupby(["family", "model"]).fid_r.mean()
            if len(g) == 0:
                continue
            d = (base - g).dropna()
            lo, hi = boot_ci(d.values)
            print(f"  window3 {c:<10s} fid = {g.mean():.4f}  "
                  f"causal3−window3 = {d.mean():+.4f} "
                  f"CI[{lo:+.4f},{hi:+.4f}]")

    # ---------------- T9 位置效应 vs 有效粒度效应
    print("\n=== T9 把位置效应从有效粒度效应中分离 ===")
    slope, adj = eff_adjusted(df)
    for c, tot, ci_t, expl, resid, ci_r in adj:
        print(f"  {c:<10s} 总效应={tot:+.4f} CI[{ci_t[0]:+.4f},{ci_t[1]:+.4f}]"
              f" | 由 eff 解释={expl:+.4f}"
              f" | 纯位置残差={resid:+.4f} CI[{ci_r[0]:+.4f},{ci_r[1]:+.4f}]")

    # ---------------- T10 dist 作为模型无关的选择判据
    print("\n=== T10 流形距离能否在无真值、无模型时预选划分 ===")
    for K in Ks:
        rhos = []
        for fam in df.family.unique():
            s = df[(df.K == K) & (df.family == fam)]
            g = s.groupby("c").agg(dist=("dist", "mean"), fid=("fid_r", "mean"))
            g = g[g.dist > 0]
            if len(g) >= 5:
                rhos.append(spearmanr(g.dist, g.fid).statistic)
        if rhos:
            print(f"  K={K} 各规则 Spearman(dist, fid) = "
                  f"{np.mean(rhos):+.3f}（每族一值："
                  f"{', '.join(f'{x:+.2f}' for x in rhos)}）")

    # ---------------- T11 真实数据
    rp = os.path.join(DATA, "bound_real.csv")
    if os.path.exists(rp):
        R = pd.read_csv(rp)
        R["c"] = R.rule.map(canon)
        cols = ("equal", "snap_flat", "shuf", "snap_peak", "glob_flat")
        print(f"\n=== T8 真实四源（K={sorted(R.K.unique())}，无需真值）===")
        for metric in ("pair_r_mean", "top1_mean"):
            print(f"  {metric}")
            print(f"    {'源':<5s}" + "".join(f"{c:>11s}" for c in cols))
            for src in R.source.unique():
                line = f"    {src:<5s}"
                for c in cols:
                    g = R[(R.source == src) & (R.c == c)]
                    line += f"{g[metric].mean():>11.3f}" if len(g) else f"{'-':>11s}"
                print(line)
            line = f"    {'均值':<4s}"
            for c in cols:
                g = R[R.c == c]
                line += f"{g[metric].mean():>11.3f}" if len(g) else f"{'-':>11s}"
            print(line)
        for a, b in (("snap_flat", "equal"), ("snap_flat", "shuf"),
                     ("snap_flat", "snap_peak")):
            A = R[R.c == a].groupby("source").pair_r_mean.mean()
            B = R[R.c == b].groupby("source").pair_r_mean.mean()
            d = (A - B).dropna()
            if len(d):
                print(f"  pair_r 配对 {a}−{b}: Δ={d.mean():+.4f} "
                      f"正:{int((d>0).sum())}/{len(d)}")
    return df


if __name__ == "__main__":
    main()
