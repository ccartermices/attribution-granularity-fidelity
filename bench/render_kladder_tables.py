"""把 K 阶梯的四张表渲染进 35 号报告（正文数字只由 CSV 生成）。"""
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyse_kladder as A  # noqa: E402

ROOT = os.path.dirname(HERE)
REPORT = os.path.join(ROOT, "reports", "35_粒度阶梯稳健性_20261124.md")


def t5(d):
    """证书与区分力：每个单元内 12 个格子的秩相关。"""
    rows = []
    for u in A.ORDER:
        q = d[d.unit == u]
        if not len(q):
            continue
        rows.append([
            A.SHORT[u],
            f"{spearmanr(q.ens_disp, q.fid_r).statistic:+.3f}",
            f"{spearmanr(q.rho_pred, q.fid_r).statistic:+.3f}",
            f"{spearmanr(q.hybrid_agree, q.fid_r).statistic:+.3f}",
            f"{q.ens_disp.mean():.3f}",
        ])
    return A.md(["单元", "ρ(集成离散度, 保真度)", "ρ(预测精度, 保真度)",
                 "ρ(混合点一致度, 保真度)", "集成离散度均值"], rows)


def main():
    d = A.load()
    vp = os.path.join(A.DATA, "k_ladder_validate.csv")
    val = pd.read_csv(vp) if os.path.exists(vp) else None
    tabs = {"T1": A.t1(d), "T2": A.t2(d), "T3": A.t3(d), "T4": A.t4(val),
            "T5": t5(d)}

    s = open(REPORT, encoding="utf-8").read()
    for k, v in tabs.items():
        pat = re.compile(rf"(<!--TABLE:{k}-->)(.*?)(<!--/TABLE:{k}-->)", re.S)
        if not pat.search(s):
            print(f"  [warn] 报告里没有 {k} 占位")
            continue
        s = pat.sub(lambda m: m.group(1) + "\n" + v + "\n" + m.group(3), s)
    open(REPORT, "w", encoding="utf-8").write(s)
    print(f"已渲染 {REPORT}")

    # 结论数字
    m = d.groupby("unit", observed=True).fid_r.mean()
    print("\n--- 结论数字 ---")
    for u in A.ORDER:
        if u in m.index:
            q = d[d.unit == u]
            print(f"  {A.SHORT[u]:<8s} fid={m[u]:.3f} top1={q.top1.mean():.3f} "
                  f"agree={q.hybrid_agree.mean():.3f} dist={q.dist.mean():.3f} "
                  f"ens={q.ens_disp.mean():.3f}")
    print(f"  causal3−K16 = {m['causal3'] - m['window16']:.3f}")
    print(f"  K2−K16 = {m['window2'] - m['window16']:.3f}")


if __name__ == "__main__":
    main()
