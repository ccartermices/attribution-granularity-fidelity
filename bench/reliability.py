"""目标量可靠性：pair_r / top-1 的分半信度。

为什么需要
----------
31 号报告说"几何判据在真实数据上失败"。在把原因归给代理之前，必须先确认
**目标本身可不可靠**：如果同一划分的 pair_r 在样本的两半上都不一致，那么任何
代理都不可能预测它，判据也无法被检验。这是信度上限问题，不是模型问题。

做法
----
完全复刻 boundaries.run_real 的协议（80/20、seed 0、n_test=300、n_bg=10），
但把测试样本按奇偶分成两半，分别算 pair_r 与 top-1，再跨 20 种划分求相关。
Spearman-Brown 校正给出全长信度：r_full = 2r / (1 + r)。

用法
----
python bench/reliability.py
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import boundaries as B      # noqa: E402

DATA = os.path.join(ROOT, "data")
K = 8
N_TEST = 300
N_BG = 10
SEED = 0


def half_stats(v, ks):
    """v: dict name -> (2^K, n)。返回两半上的 (pair_r, top1)。"""
    n = v[ks[0]].shape[1]
    out = {}
    for tag, sl in (("A", slice(0, n // 2)), ("B", slice(n // 2, None))):
        sv = {nm: B.sv_from_v(v[nm][:, sl], K) for nm in ks}
        pr = [float(pearsonr(sv[a].ravel(), sv[b].ravel())[0])
              for a, b in itertools.combinations(ks, 2)]
        t1 = [float((sv[a].argmax(1) == sv[b].argmax(1)).mean())
              for a, b in itertools.combinations(ks, 2)]
        out[tag] = (float(np.mean(pr)), float(np.mean(t1)))
    return out


def run(srcs=("rad", "bra", "car", "ppg")):
    from law import model_factories
    import probe_what as PW
    FAC = model_factories()
    rows = []
    for src in srcs:
        X, T = PW.load(src)
        y = T["SBP_a"].values.astype(np.float64)
        y = (y - y.mean()) / y.std()
        rs = np.random.RandomState(SEED)
        ii = rs.permutation(len(y))
        tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]
        preds = {nm: fac(X[tr], y[tr]) for nm, fac in FAC.items()}
        rules = B.build_rules(K, X[tr], with_global=True)
        Xte, Xbg = X[te][:N_TEST], X[tr][:32]
        for rname, edges in rules.items():
            v = B.partition_v(preds, Xte, Xbg, edges, n_bg=N_BG, seed=0)
            hs = half_stats(v, list(FAC))
            rows.append(dict(source=src, rule=rname,
                             pair_r_A=hs["A"][0], pair_r_B=hs["B"][0],
                             top1_A=hs["A"][1], top1_B=hs["B"][1]))
            print(f"  [{src}] {rname:<11s} pair_r A/B="
                  f"{hs['A'][0]:+.3f}/{hs['B'][0]:+.3f}", flush=True)
    R = pd.DataFrame(rows)
    print("\n=== 分半信度（跨 20 种划分，n=20）===")
    summ = []
    for src, g in R.groupby("source"):
        rp = spearmanr(g.pair_r_A, g.pair_r_B).statistic
        rt = spearmanr(g.top1_A, g.top1_B).statistic
        summ.append(dict(source=src, n=len(g),
                         r_pair_half=rp, r_pair_full=2 * rp / (1 + rp),
                         r_top1_half=rt, r_top1_full=2 * rt / (1 + rt),
                         sd_pair_half=float(g.pair_r_A.std()),
                         sd_top1_half=float(g.top1_A.std())))
        print(f"  {src:<5s} r_pair half={rp:+.3f} full(折半校正)={2 * rp / (1 + rp):+.3f}"
              f" | r_top1 half={rt:+.3f} full={2 * rt / (1 + rt):+.3f}")
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(DATA, "bound_reliability.csv"), index=False)
    R.to_csv(os.path.join(DATA, "bound_reliability_raw.csv"), index=False)
    print(f"\n  平均：r_pair_full={S.r_pair_full.mean():+.3f} "
          f"r_top1_full={S.r_top1_full.mean():+.3f}")
    print(f"  可达到的 |rho| 上限（sqrt 信度）："
          f"{np.sqrt(max(S.r_pair_full.mean(), 0)):.3f}")
    print(f"\n  已写入 {os.path.join(DATA, 'bound_reliability.csv')}")


if __name__ == "__main__":
    run()
