"""把 32 号报告的表格从 CSV 渲染进去，禁止手写数字。

报告里每个表格位置写成
    <!--TABLE:T1-->
    <!--/TABLE:T1-->
用法
----
python bench/render_gen_tables.py            # 就地替换 32 号报告
python bench/render_gen_tables.py --print    # 只打印
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
REPORT = os.path.join(ROOT, "32_生成模型流形判据_20261124.md")

SRC = ["rad", "bra", "car", "ppg"]
PROX = ["d_vae", "d_vae_seam", "d_dif", "d_dif_seam",
        "d_pca", "d_pca_seam", "dist_param", "seam_jump"]
GEN = ["d_vae", "d_vae_seam", "d_dif", "d_dif_seam"]
NAME = {"d_vae": "VAE 重构（全局）", "d_vae_seam": "VAE 重构（接缝）",
        "d_dif": "扩散一步去噪（全局）", "d_dif_seam": "扩散一步去噪（接缝）",
        "d_pca": "PCA 重构（全局，对照）", "d_pca_seam": "PCA 重构（接缝，对照）",
        "dist_param": "参数化 φ 投影（31 号旧代理）", "seam_jump": "接缝跳变能量（非流形量）"}


def md(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def load():
    d = pd.read_csv(os.path.join(DATA, "manifold_gen_real.csv"))
    s = pd.read_csv(os.path.join(DATA, "manifold_gen_stats.csv"))
    m = pd.read_csv(os.path.join(DATA, "manifold_gen_summary.csv"))
    n = pd.read_csv(os.path.join(DATA, "manifold_gen_null.csv"))
    r = pd.read_csv(os.path.join(DATA, "bound_reliability.csv"))
    return d, s, m, n, r


# ------------------------------------------------------------------ 表
def t1(d):
    rows = []
    for src in SRC:
        g = d[d.source == src]
        r = [src]
        for k in ("vae", "dif25", "dif75", "pca"):
            fl = g[f"floor_{k}"].iloc[0]
            hy = {"vae": g.d_vae, "dif25": g.d_dif25,
                  "dif75": g.d_dif75, "pca": g.d_pca}[k].median()
            r += [f"{fl:.5f}", f"{hy:.5f}", f"{hy / fl:.1f}×"]
        rows.append(r)
    return md(["源", "VAE 噪声底", "VAE 混合中位", "动态范围",
               "扩散t25 底", "混合中位", "范围",
               "扩散t75 底", "混合中位", "范围",
               "PCA 底", "混合中位", "范围"], rows)


def _rho_table(s, target):
    rows = []
    for p in PROX:
        r = [NAME[p]]
        vals = []
        for src in SRC:
            v = s[(s.proxy == p) & (s.target == target) & (s.source == src)].rho.iloc[0]
            vals.append(v)
            r.append(f"{v:+.3f}")
        r.append(f"{np.mean(vals):+.3f}")
        rows.append(r)
    return md(["代理", *SRC, "均值"], rows)


def t2(s):
    return _rho_table(s, "pair_r")


def t3(s):
    return _rho_table(s, "top1")


def t4(s):
    rows = []
    for p in PROX:
        r = [NAME[p]]
        vals = []
        for src in SRC:
            v = s[(s.proxy == p) & (s.target == "pair_r")
                  & (s.source == src)].rho_aeff.iloc[0]
            vals.append(v)
            r.append(f"{v:+.3f}")
        r.append(f"{np.mean(vals):+.3f}")
        rows.append(r)
    return md(["代理", *SRC, "均值"], rows)


def t8(s):
    rows = []
    for p in PROX:
        r = [NAME[p]]
        vals = []
        for src in SRC:
            v = s[(s.proxy == p) & (s.target == "top1")
                  & (s.source == src)].rho_aeff.iloc[0]
            vals.append(v)
            r.append(f"{v:+.3f}")
        r.append(f"{np.mean(vals):+.3f}")
        rows.append(r)
    return md(["代理", *SRC, "均值"], rows)


def t5(m, n):
    rows = []
    for p in PROX:
        for t in ("pair_r", "top1"):
            a = m[(m.proxy == p) & (m.target == t)].iloc[0]
            b = n[(n.proxy == p) & (n.target == t)].iloc[0]
            rows.append([NAME[p], "pair_r" if t == "pair_r" else "top-1",
                         f"{a.pooled:+.3f}", f"{a.loo_min:+.3f}",
                         f"{a.loo_max:+.3f}", f"{a.perm_p:.3f}"])
    return md(["代理", "目标", "合并 ρ", "LOO 最负", "LOO 最正", "置换 p"], rows)


def t6(m):
    rows = []
    for p in GEN:
        for t in ("pair_r", "top1"):
            a = m[(m.proxy == p) & (m.target == t)].iloc[0]
            ok = (a.S2_S1_pass and a.S4_S3_pass and a.S4_pass and a.S5_pass)
            rows.append([NAME[p], "pair_r" if t == "pair_r" else "top-1",
                         f"{int(a.S1_n_sources)}/4", f"{int(a.S3_n_sources)}/4",
                         "过" if a.S4_pass else "不过",
                         "过" if a.S5_pass else "不过",
                         "支持" if ok else "不支持"])
    return md(["代理", "目标", "S1", "S3", "S4", "S5", "结论"], rows)


def t7(r):
    rows = []
    for _, g in r.iterrows():
        rows.append([g.source, f"{g.r_pair_half:+.3f}", f"{g.r_pair_full:+.3f}",
                     f"{g.r_top1_half:+.3f}", f"{g.r_top1_full:+.3f}",
                     f"{np.sqrt(max(g.r_pair_full, 0)):.3f}",
                     f"{np.sqrt(max(g.r_top1_full, 0)):.3f}"])
    rows.append(["均值", f"{r.r_pair_half.mean():+.3f}", f"{r.r_pair_full.mean():+.3f}",
                 f"{r.r_top1_half.mean():+.3f}", f"{r.r_top1_full.mean():+.3f}",
                 f"{np.sqrt(max(r.r_pair_full.mean(), 0)):.3f}",
                 f"{np.sqrt(max(r.r_top1_full.mean(), 0)):.3f}"])
    return md(["源", "pair_r 半", "pair_r 全长", "top-1 半", "top-1 全长",
               "pair_r 上限", "top-1 上限"], rows)


def t9():
    f = os.path.join(DATA, "manifold_gen_stats_noglob.csv")
    if not os.path.exists(f):
        return "（缺 manifold_gen_stats_noglob.csv）"
    g = pd.read_csv(f)
    rows = []
    for p in PROX:
        r = [NAME[p]]
        for t in ("pair_r", "top1"):
            a = g[(g.proxy == p) & (g.target == t)].iloc[0]
            r += [f"{a.rho_rad:+.3f}", f"{a.rho_bra:+.3f}", f"{a.rho_car:+.3f}",
                  f"{a.rho_ppg:+.3f}", f"{a.rho_mean:+.3f}",
                  f"{int(a.n_le_040)}/4"]
        rows.append(r)
    return md(["代理", "pair_r rad", "bra", "car", "ppg", "均值", "≤−0.4",
               "top-1 rad", "bra", "car", "ppg", "均值", "≤−0.4"], rows)


def t10():
    f = os.path.join(DATA, "blend_test.csv")
    if not os.path.exists(f):
        return "（缺 blend_test.csv）"
    b = pd.read_csv(f)
    rows = []
    for src in SRC + ["全部"]:
        g = b if src == "全部" else b[b.source == src]
        rows.append([
            src,
            f"{g.d_vae_hard.mean():.5f}", f"{g.d_vae_soft.mean():.5f}",
            f"{np.median(g.d_vae_soft / g.d_vae_hard):.2f}",
            f"{np.median(g.d_pca_soft / g.d_pca_hard):.2f}",
            f"{g.pair_r_hard.mean():.4f}", f"{g.pair_r_soft.mean():.4f}",
            f"{(g.pair_r_soft - g.pair_r_hard).mean():+.4f}",
            f"{g.top1_hard.mean():.4f}", f"{g.top1_soft.mean():.4f}",
            f"{(g.top1_soft - g.top1_hard).mean():+.4f}",
            f"{np.median(np.abs(g.pair_r_soft - g.pair_r_hard)):.4f}"])
    return md(["源", "d_vae 硬", "d_vae 软", "比值", "d_pca 比值",
               "pair_r 硬", "pair_r 软", "Δ", "top-1 硬", "top-1 软", "Δ",
               "|Δpair_r| 中位"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    d, s, m, n, r = load()
    tabs = {"T1": t1(d), "T2": t2(s), "T3": t3(s), "T4": t4(s),
            "T5": t5(m, n), "T6": t6(m), "T7": t7(r), "T8": t8(s),
            "T9": t9(), "T10": t10()}
    if a.print or not os.path.exists(REPORT):
        for k, v in tabs.items():
            print(f"\n--- {k} ---\n{v}")
        return
    txt = open(REPORT, encoding="utf-8").read()
    for k, v in tabs.items():
        pat = re.compile(r"(<!--TABLE:%s-->)(.*?)(<!--/TABLE:%s-->)" % (k, k), re.S)
        if not pat.search(txt):
            print(f"  警告：报告里没有 {k} 标记")
            continue
        txt = pat.sub(lambda mm: mm.group(1) + "\n" + v + "\n" + mm.group(3), txt)
    open(REPORT, "w", encoding="utf-8").write(txt)
    print(f"已渲染 {REPORT}")


if __name__ == "__main__":
    main()
