"""把 34 号报告的表从 CSV 渲染进去。"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
REPORT = os.path.join(ROOT, "34_现成判据对照_20261124.md")

SRC = ["rad", "bra", "car", "ppg"]
MET = ["del_auc", "roar1", "roar4", "kar1", "kar4", "rand_r"]
NAME = {"del_auc": "deletion AUC", "roar1": "ROAR k=1",
        "roar4": "ROAR k=4", "kar1": "KAR k=1", "kar4": "KAR k=4",
        "rand_r": "model randomization"}
GOOD = {"del_auc": "高", "roar1": "高", "roar4": "高",
        "kar1": "高", "kar4": "高", "rand_r": "低"}


def md(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |",
           "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def t_rho(kind):
    """kind: 'all' 或 'noglob'。"""
    f = "faith_baselines_stats.csv" if kind == "all" else "faith_baselines_noglob.csv"
    g = pd.read_csv(os.path.join(DATA, f))
    rows = []
    for m in MET:
        a = g[g.metric == m].iloc[0]
        r = [NAME[m], GOOD[m]]
        for s in SRC:
            if kind == "all":
                d = pd.read_csv(os.path.join(DATA, "faith_baselines_merged.csv"))
                d = d[d.source == s]
                r.append(f"{spearmanr(d[m], d.pair_r_mean).statistic:+.3f}")
            else:
                r.append(f"{a['pair_' + s]:+.3f}")
        r.append(f"{a.rho_pair_mean:+.3f}")
        rows.append(r)
    return md(["判据", "好=", *SRC, "均值"], rows)


def t_top1(kind):
    f = "faith_baselines_stats.csv" if kind == "all" else "faith_baselines_noglob.csv"
    g = pd.read_csv(os.path.join(DATA, f))
    d = pd.read_csv(os.path.join(DATA, "faith_baselines_merged.csv"))
    rows = []
    for m in MET:
        a = g[g.metric == m].iloc[0]
        r = [NAME[m]]
        if kind == "all":
            for s in SRC:
                dd = d[d.source == s]
                r.append(f"{spearmanr(dd[m], dd.top1_mean).statistic:+.3f}")
        else:
            for s in SRC:
                r.append(f"{a['top1_' + s]:+.3f}")
        r.append(f"{a.rho_top1_mean:+.3f}")
        rows.append(r)
    return md(["判据", *SRC, "均值"], rows)


def t_cross():
    """判据之间的源内相关（四源平均）。"""
    d = pd.read_csv(os.path.join(DATA, "faith_baselines_merged.csv"))
    rows = []
    for a in MET:
        r = [NAME[a]]
        for b in MET:
            v = [spearmanr(g[a], g[b]).statistic for _, g in d.groupby("source")]
            r.append(f"{np.mean(v):+.2f}" if a != b else "—")
        rows.append(r)
    return md(["判据", *[NAME[b] for b in MET]], rows)


def t_range():
    d = pd.read_csv(os.path.join(DATA, "faith_baselines_merged.csv"))
    n = d[~d.rule.str.startswith("glob")]
    rows = []
    for m in MET:
        rows.append([NAME[m], f"{d[m].min():.3f}", f"{d[m].median():.3f}",
                     f"{d[m].max():.3f}", f"{n[m].min():.3f}",
                     f"{n[m].max():.3f}"])
    return md(["判据", "全 80 最小", "中位", "最大",
               "剔 glob 最小", "剔 glob 最大"], rows)


def t_dvae():
    """各对照判据与几何判据 d_vae_seam 的源内相关。"""
    d = pd.read_csv(os.path.join(DATA, "faith_baselines_merged.csv"))
    rows = []
    for m in MET:
        v = [spearmanr(g[m], g.d_vae_seam).statistic for _, g in d.groupby("source")]
        rows.append([NAME[m], *[f"{x:+.3f}" for x in v], f"{np.mean(v):+.3f}"])
    return md(["对照判据", *SRC, "均值"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    tabs = {"F1": t_rho("all"), "F2": t_top1("all"), "F3": t_cross(),
            "F4": t_range(), "F5": t_rho("noglob"), "F6": t_top1("noglob"),
            "F7": t_dvae()}
    if a.print or not os.path.exists(REPORT):
        for k, v in tabs.items():
            print(f"\n--- {k} ---\n{v}")
        return
    txt = open(REPORT, encoding="utf-8").read()
    for k, v in tabs.items():
        pat = re.compile(r"(<!--TABLE:%s-->)(.*?)(<!--/TABLE:%s-->)" % (k, k), re.S)
        if not pat.search(txt):
            print(f"  警告：缺 {k} 标记")
            continue
        txt = pat.sub(lambda mm: mm.group(1) + "\n" + v + "\n" + mm.group(3), txt)
    open(REPORT, "w", encoding="utf-8").write(txt)
    print(f"已渲染 {REPORT}")


if __name__ == "__main__":
    main()
