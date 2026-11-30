"""K 阶梯稳健性分析 + 表格渲染。

读 data/k_ladder.csv（四族 × K∈{2,4,8,16} × 三模型）与 k_ladder_validate.csv
（采样估计量 vs 精确解）。所有数字进 Markdown 表，正文引用这四张表。
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

ORDER = ["causal3", "window2", "window4", "window8", "window16"]
SHORT = {"causal3": "causal3", "window2": "K=2", "window4": "K=4",
         "window8": "K=8", "window16": "K=16"}
MODEL = {"ridge": "ridge", "gbm": "GBM", "mlp": "MLP"}


def load(suffix=""):
    d = pd.read_csv(os.path.join(DATA, f"k_ladder{suffix}.csv"))
    # 流形距离由 dist_k.py 统一给出（主循环里抽样取不到有代表性的联盟）
    dp = os.path.join(DATA, f"k_ladder_dist{suffix}.csv")
    if os.path.exists(dp):
        k = pd.read_csv(dp)
        m = {int(r.K): r.dist for r in k[k.kind == "mix"].itertuples()}
        d["dist"] = [m.get(int(v), 0.0) for v in d.K]
    d["unit"] = pd.Categorical(d.unit, ORDER, ordered=True)
    return d


def md(head, rows):
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def t1(d):
    """保真度：族 × 单元 × 模型。"""
    rows = []
    for fam, g in d.groupby("family", sort=False):
        for u in ORDER:
            q = g[g.unit == u]
            if not len(q):
                continue
            r = [fam, SHORT[u]]
            r += [f"{q[q.model == m].fid_r.iloc[0]:.3f}" for m in MODEL]
            r.append(f"{q.fid_r.mean():.3f}")
            rows.append(r)
    return md(["机制", "单元", "ridge", "GBM", "MLP", "均值"], rows)


def t2(d):
    """均值、标准差、模型间跨度 —— 跨度是否随聚合而收缩。"""
    rows = []
    for u in ORDER:
        q = d[d.unit == u]
        if not len(q):
            continue
        spread = q.groupby("family", observed=True).fid_r.agg(lambda z: z.max() - z.min())
        rows.append([SHORT[u], f"{q.fid_r.mean():.3f}", f"{q.fid_r.std():.3f}",
                     f"{q.fid_r.min():.3f}", f"{q.fid_r.max():.3f}",
                     f"{spread.mean():.3f}"])
    return md(["单元", "均值", "标准差", "最小", "最大", "模型间跨度（族内均值）"], rows)


def t3(d):
    """区分力：单元内 Spearman(保真度, 预测精度)，12 个格子上算。"""
    rows = []
    for u in ORDER:
        q = d[d.unit == u]
        if not len(q) or q.rho_pred.isna().all():
            continue
        rows.append([SHORT[u], f"{spearmanr(q.fid_r, q.rho_pred).statistic:+.3f}",
                     f"{spearmanr(q.fid_r, q.hybrid_agree).statistic:+.3f}",
                     f"{q.dist.mean():.3f}" if q.dist.notna().any() else "—"])
    return md(["单元", "Spearman(保真度, 预测精度)", "Spearman(保真度, 混合点一致度)",
               "流形距离"], rows)


def t4(val):
    if val is None or not len(val):
        return "（缺 k_ladder_validate.csv）"
    rows = []
    for K in sorted(val.K.unique()):
        q = val[val.K == K]
        rows.append([f"K={K}", f"{q.sv_rho.mean():.3f}", f"{q.sv_rho.min():.3f}",
                     f"{q.fid_exact.mean():.3f}", f"{q.fid_perm.mean():.3f}",
                     f"{np.abs(q.fid_perm - q.fid_exact).max():.3f}"])
    return md(["K", "归因 Spearman（采样 vs 精确）", "最小", "fid 精确", "fid 采样",
               "最大绝对差"], rows)


def main():
    d = load()
    vp = os.path.join(DATA, "k_ladder_validate.csv")
    val = pd.read_csv(vp) if os.path.exists(vp) else None

    print("=== T1 保真度 ===")
    print(t1(d))
    print("\n=== T2 分布与跨度 ===")
    print(t2(d))
    print("\n=== T3 区分力 ===")
    print(t3(d))
    dp = os.path.join(DATA, "k_ladder_dist.csv")
    if os.path.exists(dp):
        base = pd.read_csv(dp)
        base = base[base.kind == "real"].dist.iloc[0]
        print(f"\n（流形距离基线：真实波形自身 {base:.4f}；距列表中的值均含此基线）")
    print("\n=== T4 估计量校验 ===")
    print(t4(val))

    # 结论用的几个数
    m = d.groupby("unit", observed=True).fid_r.mean()
    spread = d.groupby(["unit", "family"], observed=True).fid_r.agg(
        lambda z: z.max() - z.min()).groupby("unit").mean()
    print("\n--- 摘要数字 ---")
    for u in ORDER:
        if u in m.index:
            print(f"  {SHORT[u]:<8s} 均值={m[u]:.3f} 跨度={spread[u]:.3f} "
                  f"dist={d[d.unit == u].dist.mean():.3f}")
    print(f"  跨度比 causal3/K=16 = {spread['causal3'] / spread['window16']:.2f}")


if __name__ == "__main__":
    main()
