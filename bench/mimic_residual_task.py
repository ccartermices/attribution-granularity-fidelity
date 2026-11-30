# -*- coding: utf-8 -*-
"""MIMIC-BP 残差目标的可学性核验：三个模型类在同一划分上的测试 R²。

正文 Methods 用它说明"残差化之后任务仍然非平凡"。数字只在这里产生，
由 build_paper_registry.py 采集进 registry_paper.json，正文不手写。

用法
----
python bench/mimic_residual_task.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "readout_locality")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import external_validation as EV   # noqa: E402
import faith_baselines as FB       # noqa: E402
from law import model_factories    # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y, _ = EV.load_mimic()
    FAC = model_factories()
    rows = []
    for seed in (0, 1, 2):
        rs = np.random.RandomState(seed)
        ii = rs.permutation(len(y))
        ntr = int(0.8 * len(y))
        tr, te = ii[:ntr], ii[ntr:]
        for name in ("ridge", "mlp", "gbm"):
            pred = FAC[name](X[tr], y[tr])
            rows.append(dict(dataset="mimicbp_residual", model=name, seed=seed,
                             r2_test=float(FB.r2(y[te], pred(X[te]))), n=len(y)))
            print(f"  s{seed} {name:<6s} r2={rows[-1]['r2_test']:.3f}")
    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "mimic_residual_task.csv")
    df.to_csv(p, index=False)
    print("\n三 seed 均值：")
    print(df.groupby("model").r2_test.agg(["mean", "std"]).round(3).to_string())
    print(f"\n已写入 {p}（{len(df)} 行）")


if __name__ == "__main__":
    main()
