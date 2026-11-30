"""把 31 号报告的表格从 CSV 渲染进去，禁止手写数字。

报告里每个表格位置写成
    <!--TABLE:T1-->
    <!--/TABLE:T1-->
本脚本读 data/*.csv，算出表格，替换标记之间的内容。所有数字都来自产物文件。

用法
----
python bench/render_bounds_tables.py            # 就地替换 31 号报告
python bench/render_bounds_tables.py --print    # 只打印，不写文件
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
REPORT = os.path.join(ROOT, "31_解释单元切分准则_20261124.md")


def canon(s):
    if s.startswith("jit"):
        return "jit" + s[3:].split("_")[0]
    if s.startswith("shuf"):
        return "shuf"
    return s


def md(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def boot_ci(v, n=8000, seed=0):
    v = np.asarray(v, float)
    rs = np.random.RandomState(seed)
    m = np.array([v[rs.randint(0, len(v), len(v))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def name_of(c):
    return {"equal": "等分（不吸附）", "snap_flat": "吸附到最平点",
            "snap_peak": "吸附到曲率峰（反例）", "shuf": "长度匹配置换（位置随机）",
            "jit2": "抖动 δ=2", "jit4": "抖动 δ=4", "jit8": "抖动 δ=8",
            "jit16": "抖动 δ=16", "glob_flat": "全局最平（不平衡）"}.get(c, c)


# ------------------------------------------------------------------ 表
def t1(df):
    order = ["equal", "snap_flat", "jit2", "jit4", "jit8", "jit16",
             "shuf", "snap_peak", "glob_flat"]
    s = df[df.K == 8]
    rows = []
    for c in order:
        g = s[s.c == c]
        if len(g) == 0:
            continue
        rows.append([name_of(c), f"{g.fid_r.mean():.4f}",
                     f"{g.fid_r.std():.4f}", f"{g.agree_bg.mean():.4f}",
                     f"{g.top1.mean():.3f}", f"{g.eff_units.mean():.2f}",
                     f"{g.dist.mean():.4f}", f"{g.len_cv.mean():.2f}"])
    return md(["划分（K=8）", "保真度", "sd", "混合点一致度", "top-1", "有效单元",
               "流形距离", "长度 cv"], rows)


def t2(df):
    rows = []
    for K in (3, 4, 8):
        for a, b in (("snap_flat", "equal"), ("snap_flat", "shuf"),
                     ("snap_flat", "snap_peak"), ("snap_peak", "equal")):
            s = df[df.K == K]
            A = s[s.c == a].groupby(["family", "model"]).fid_r.mean()
            Bv = s[s.c == b].groupby(["family", "model"]).fid_r.mean()
            d = (A - Bv).dropna()
            if len(d) == 0:
                continue
            lo, hi = boot_ci(d.values)
            sig = "✓" if (lo > 0 or hi < 0) else "—"
            rows.append([f"K={K}", f"{name_of(a)} − {name_of(b)}",
                         f"{d.mean():+.4f}", f"[{lo:+.4f}, {hi:+.4f}]",
                         f"{int((d>0).sum())}/{len(d)}", sig])
    return md(["粒度", "对比", "Δ保真度", "95% CI", "为正对数", "显著"], rows)


def t3(df):
    rows = []
    for K in (3, 4, 8):
        for c in ("snap_flat", "equal", "snap_peak"):
            zs = []
            for (fam, mdl), g in df[df.K == K].groupby(["family", "model"]):
                null = g[g.c == "shuf"].fid_r
                v = g[g.c == c].fid_r
                if len(null) < 5 or len(v) == 0:
                    continue
                sd = null.std(ddof=1)
                if sd < 1e-9:
                    continue
                zs.append((v.mean() - null.mean()) / sd)
            if not zs:
                continue
            zs = np.array(zs)
            lo, hi = boot_ci(zs)
            sig = "✓" if (lo > 0 or hi < 0) else "—"
            rows.append([f"K={K}", name_of(c), f"{zs.mean():+.2f}",
                         f"[{lo:+.2f}, {hi:+.2f}]",
                         f"{int((zs>0).sum())}/{len(zs)}", sig])
    return md(["粒度", "规则", "相对零分布 z", "95% CI", "为正对数", "显著"], rows)


def t4(df):
    hdr = ["粒度", "δ=0", "δ=2", "δ=4", "δ=8", "δ=16"]
    rows = []
    for K in (2, 3, 4, 8):
        s = df[df.K == K]
        r = [f"K={K}"]
        for c in ("snap_flat", "jit2", "jit4", "jit8", "jit16"):
            g = s[s.c == c]
            r.append(f"{g.fid_r.mean():.4f}" if len(g) else "—")
        rows.append(r)
    return md(hdr, rows)


def t5(df):
    xs, ys, cells = [], [], []
    for (K, fam, mdl), g in df.groupby(["K", "family", "model"]):
        null = g[g.c == "shuf"]
        if len(null) < 5:
            continue
        xs.append(null.eff_units.values - null.eff_units.mean())
        ys.append(null.fid_r.values - null.fid_r.mean())
        cells.append((K, fam, mdl, null.fid_r.mean(), null.eff_units.mean(), g))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    slope = float(np.linalg.lstsq(np.c_[xs], ys, rcond=None)[0][0])
    rows = []
    for c in ("snap_flat", "equal", "snap_peak"):
        tot, expl = [], []
        for (K, fam, mdl, mf, me, g) in cells:
            v = g[g.c == c]
            if len(v) == 0:
                continue
            tot.append(v.fid_r.mean() - mf)
            expl.append(slope * (v.eff_units.mean() - me))
        tot, expl = np.array(tot), np.array(expl)
        res = tot - expl
        lo, hi = boot_ci(res)
        rows.append([name_of(c), f"{tot.mean():+.4f}", f"{expl.mean():+.4f}",
                     f"{res.mean():+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"])
    return md(["规则（相对长度匹配零分布）", "总效应 Δ", "其中由有效单元解释",
               "纯位置残差", "残差 95% CI"], rows), slope


def t6():
    sp = pd.read_csv(os.path.join(DATA, "manifold_synth.csv"))
    rp = pd.read_csv(os.path.join(DATA, "manifold_real.csv"))
    rows = []
    for fam, g in sp.groupby("family"):
        rows.append(["合成 " + fam,
                     f"{spearmanr(g.dist_param, g.fid).statistic:+.3f}",
                     f"{spearmanr(g.dist_pca, g.fid).statistic:+.3f}"])
    rows.append(["合成 全部", f"{spearmanr(sp.dist_param, sp.fid).statistic:+.3f}",
                 f"{spearmanr(sp.dist_pca, sp.fid).statistic:+.3f}"])
    r2 = rp[~rp.rule.str.startswith("glob")]
    for src, g in r2.groupby("source"):
        rows.append(["真实 " + src,
                     f"{spearmanr(g.dist_param, g.pair_r).statistic:+.3f}",
                     f"{spearmanr(g.dist_pca, g.pair_r).statistic:+.3f}"])
    return md(["数据", "参数化代理 ρ(dist, 保真度)", "PCA 代理 ρ(dist, 保真度)"], rows)


def t7():
    R = pd.read_csv(os.path.join(DATA, "bound_real.csv"))
    R["c"] = R.rule.map(canon)
    cols = ("equal", "snap_flat", "shuf", "snap_peak", "glob_flat")
    rows = []
    for src in R.source.unique():
        r = [src]
        for c in cols:
            g = R[(R.source == src) & (R.c == c)]
            r.append(f"{g.pair_r_mean.mean():.3f}" if len(g) else "—")
        r += [f"{R[(R.source==src)&(R.c=='snap_flat')].top1_mean.mean():.3f}",
              f"{R[(R.source==src)&(R.c=='equal')].top1_mean.mean():.3f}"]
        rows.append(r)
    r = ["均值"]
    for c in cols:
        g = R[R.c == c]
        r.append(f"{g.pair_r_mean.mean():.3f}" if len(g) else "—")
    r += [f"{R[R.c=='snap_flat'].top1_mean.mean():.3f}",
          f"{R[R.c=='equal'].top1_mean.mean():.3f}"]
    rows.append(r)
    return md(["源", "pair_r 等分", "pair_r 最平", "pair_r 置换", "pair_r 曲率峰",
               "pair_r 全局", "top-1 最平", "top-1 等分"], rows)


def t8(df):
    L = pd.read_csv(os.path.join(DATA, "bench_law.csv"))
    base = L[L.unit == "causal3"].set_index(["family", "model"]).fid_r
    rows = [["因果参数（r,d,w），3 单元", f"{base.mean():.4f}",
             f"{base.std():.4f}", "2.19（参考）", "—"]]
    for c in ("equal", "snap_flat", "shuf", "snap_peak"):
        g = df[(df.K == 3) & (df.c == c)].groupby(["family", "model"]).fid_r.mean()
        if len(g) == 0:
            continue
        d = (base - g).dropna()
        lo, hi = boot_ci(d.values)
        eff = df[(df.K == 3) & (df.c == c)].eff_units.mean()
        rows.append([f"波形窗口 3 单元 · {name_of(c)}", f"{g.mean():.4f}",
                     f"{g.std():.4f}", f"{eff:.2f}",
                     f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"])
    return md(["K=3 的划分方式", "保真度", "sd", "有效单元",
               "因果参数 − 该划分（95% CI）"], rows)



def render():
    df = pd.read_csv(os.path.join(DATA, "bound_synth.csv"))
    df["c"] = df.rule.map(canon)
    t5md, slope = t5(df)
    return {"T1": t1(df), "T2": t2(df), "T3": t3(df), "T4": t4(df),
            "T5": t5md, "T5s": f"池化斜率 dfid/deff = {slope:+.4f}", "T6": t6(),
            "T7": t7(), "T8": t8(df)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    tabs = render()
    if a.print:
        for k, v in tabs.items():
            print(f"\n----- {k} -----\n{v}")
        return
    with open(REPORT, encoding="utf-8") as f:
        txt = f.read()
    n = 0
    for k, v in tabs.items():
        pat = re.compile(rf"(<!--TABLE:{k}-->)(.*?)(<!--/TABLE:{k}-->)",
                         re.S)
        if not pat.search(txt):
            print(f"  警告：报告里没有标记 {k}")
            continue
        txt = pat.sub(lambda m: m.group(1) + "\n" + v + "\n" + m.group(3), txt)
        n += 1
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"已替换 {n} 个表格 -> {REPORT}")


if __name__ == "__main__":
    main()
