# -*- coding: utf-8 -*-
"""读出目标的幅度可解释率（amp R²）：把尺度对照的因果链落到一个数上。

readout_substitution.py 在运行时打印 ampR2 但没有写盘。本脚本复用它的
数据构造（vitaldb_targets / pwdb_targets），对每个（数据集尺度 × 目标）
只算一次两参数最小二乘：y ~ 1 + (峰-谷幅度)。不做任何模型训练，
因此几十秒内跑完，产出的 CSV 直接进 registry 采集。

用法
----
python bench/readout_amp_r2.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "readout_locality")
sys.path.insert(0, HERE)

import readout_substitution as RS  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []

    Xv, Xvn, vtg = RS.vitaldb_targets()
    for name, (y, note) in vtg.items():
        for scale, X in (("vitaldb_norm", Xvn), ("vitaldb_raw", Xv)):
            rows.append(dict(dataset=scale, target=name,
                             amp_r2=RS.amp_r2(X, np.asarray(y, float)),
                             n=len(y), note=note))
            print(f"  {scale:<13s} {name:<11s} amp_r2={rows[-1]['amp_r2']:+.3f} "
                  f"n={len(y)}")

    Xp, ptg = RS.pwdb_targets()
    for name, (y, note) in list(ptg.items())[:4]:
        rows.append(dict(dataset="pwdb_rad", target=name,
                         amp_r2=RS.amp_r2(Xp, np.asarray(y, float)),
                         n=len(y), note=note))
        print(f"  {'pwdb_rad':<13s} {name:<11s} amp_r2={rows[-1]['amp_r2']:+.3f} "
              f"n={len(y)}")

    df = pd.DataFrame(rows)
    p = os.path.join(OUT, "readout_amp_r2.csv")
    df.to_csv(p, index=False)
    print(f"\n已写入 {p}（{len(df)} 行）")


if __name__ == "__main__":
    main()
