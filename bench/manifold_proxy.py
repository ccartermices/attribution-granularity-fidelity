"""流形代理的可迁移性：参数化 φ 投影 vs 数据驱动 PCA 重构残差。

问题
----
31 号实验发现：混合波形到"合法脉搏波流形"的距离，在**无真值、无模型**时就能预测
归因保真度（|Spearman| 0.87–0.92）。但那个距离用的是参数化波形模型（φ→wave），
在真实脉波上拟合极差（残差 0.60，且所有划分几乎相同），判据因此在真实数据上失效。

本脚本检验：换成从数据学出来的流形代理（训练集 PCA 重构残差）后，判据能否恢复。
两个代理都在同一批划分上算，与 bound_real.csv 的 pair_r / top1 对齐。

用法
----
python bench/manifold_proxy.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen as G            # noqa: E402
import boundaries as B     # noqa: E402

DATA = os.path.join(ROOT, "data")
K = 8
N_BG = 4
N_SAMP = 200


def parse_edges(s):
    return np.array([int(x) for x in str(s).split("|")], int)


def hybrid_subset(X, Xbg, edges, n_bg=N_BG, seed=0):
    """抽 单元/对/空/全 四类联盟，构造混合波形（与 boundaries.manifold_dist 一致）。"""
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(Xbg))
    bg = Xbg[rs.choice(len(Xbg), nb, replace=False)]
    k = len(edges) - 1
    masks = [0, 2 ** k - 1] + [1 << i for i in range(k)]
    masks += [(1 << i) | (1 << j) for i in range(k) for j in range(i + 1, k)]
    tiles = np.tile(X, (nb, 1))
    bgt = np.repeat(bg, len(X), axis=0)
    return np.vstack([np.where(B._keep_vec(edges, S, k), tiles, bgt) for S in masks])


def pca_residual(Xtr, H, q=30):
    """训练集 PCA 重构残差（相对），只用波形不用标签。"""
    mu = Xtr.mean(0)
    A = Xtr - mu
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt[:q].T
    R = (H - mu) - ((H - mu) @ V) @ V.T
    return float(np.linalg.norm(R, axis=1).mean()
                 / (np.linalg.norm(H, axis=1).mean() + 1e-12))


def do_synth():
    import run_bench as RB
    rows = []
    df = pd.read_csv(os.path.join(DATA, "bound_synth.csv"))
    for fam in df.family.unique():
        D = RB.make_data(fam, 3000, 200, seed=0)
        Xtr, Xte, Xbg = D["Xtr"], D["Xte"][:N_SAMP], D["Xtr"][:32]
        sub = df[(df.family == fam) & (df.K == K)]
        for rule, g in sub.groupby("rule"):
            e = parse_edges(g.edges.iloc[0])
            H = hybrid_subset(Xte, Xbg, e)
            rows.append(dict(family=fam, rule=rule,
                             dist_param=float(g.dist.mean()),
                             dist_pca=pca_residual(Xtr, H),
                             fid=float(g.fid_r.mean())))
        print(f"  [{fam}] done", flush=True)
    R = pd.DataFrame(rows)
    print("\n=== 合成基准：两个代理与保真度的关系（K=8，每族 9 种划分）===")
    for fam, g in R.groupby("family"):
        print(f"  {fam:<16s} Spearman(dist_param, fid)="
              f"{spearmanr(g.dist_param, g.fid).statistic:+.3f}  "
              f"Spearman(dist_pca, fid)={spearmanr(g.dist_pca, g.fid).statistic:+.3f}")
    print(f"  两代理之间 Spearman = "
          f"{spearmanr(R.dist_param, R.dist_pca).statistic:+.3f}")
    R.to_csv(os.path.join(DATA, "manifold_synth.csv"), index=False)
    return R


def do_real(srcs=("rad", "bra", "car", "ppg")):
    import probe_what as PW
    df = pd.read_csv(os.path.join(DATA, "bound_real.csv"))
    rows = []
    for src in srcs:
        X, T = PW.load(src)
        rs = np.random.RandomState(0)
        ii = rs.permutation(len(X))
        Xtr = X[ii[:int(0.8 * len(X))]]
        Xte = X[ii[int(0.8 * len(X)):]][:N_SAMP]
        Xbg = Xtr[:32]
        sub = df[df.source == src]
        for rule, g in sub.groupby("rule"):
            e = parse_edges(g.edges.iloc[0])
            H = hybrid_subset(Xte, Xbg, e)
            rows.append(dict(source=src, rule=rule,
                             dist_param=float(g.dist.mean()),
                             dist_pca=pca_residual(Xtr, H),
                             pair_r=float(g.pair_r_mean.mean()),
                             top1=float(g.top1_mean.mean()),
                             eff=float(g.eff_units.mean())))
        print(f"  [{src}] done", flush=True)
    R = pd.DataFrame(rows)
    print("\n=== 真实四源：代理 vs 跨类一致性（K=8，每源 20 种划分）===")
    for src, g in R.groupby("source"):
        g2 = g[g.rule.map(lambda s: not s.startswith("glob"))]
        print(f"  {src:<5s} dist_param 跨度={g.dist_param.max()-g.dist_param.min():.4f}"
              f"  dist_pca 跨度={g.dist_pca.max()-g.dist_pca.min():.4f}"
              f" | Spearman(pca, pair_r)={spearmanr(g2.dist_pca, g2.pair_r).statistic:+.3f}"
              f" | Spearman(pca, top1)={spearmanr(g2.dist_pca, g2.top1).statistic:+.3f}")
    g2 = R[~R.rule.str.startswith("glob")]
    print(f"\n  合并（{len(g2)} 点，剔除 glob_flat）：")
    print(f"    Spearman(dist_pca, pair_r) = {spearmanr(g2.dist_pca, g2.pair_r).statistic:+.3f}")
    print(f"    Spearman(dist_pca, top1)   = {spearmanr(g2.dist_pca, g2.top1).statistic:+.3f}")
    print(f"    Spearman(dist_param, pair_r) = {spearmanr(g2.dist_param, g2.pair_r).statistic:+.3f}")
    R.to_csv(os.path.join(DATA, "manifold_real.csv"), index=False)
    return R


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("both", "synth"):
        do_synth()
    if what in ("both", "real"):
        do_real()
