"""把"现成忠实度判据"放到同一批划分上当对照。

为什么必须做
------------
32 号报告用的判据是"混合波形离流形的距离"。审稿人一定会问：为什么不直接用
deletion / insertion、ROAR / KAR、model randomization 这些现成判据来选划分？
如果不把这些判据放在**同一批划分、同一批模型、同一批样本**上跑一遍，这一节就是空的。

五个对照（都在 mlp 上算，其余模型类只用于算目标量 pair_r / top-1）
--------------------------------------------------------------
del_auc   deletion：按 |φ| 从大到小逐个遮挡单元，遮挡后预测下降的归一化 AUC（越高越好）
ins_auc   insertion：反向插入，恢复的归一化 AUC（越高越好）
roar      k∈{1,4}：遮挡 top-k 单元后**重训**，R² 下降量（越高越好）
kar       k∈{1,4}：只保留 top-k 单元后重训，R² 保留量（越高越好）
rand_r    随机化模型权重后重算同一划分的 Shapley，与原 Shapley 的相关（越低越"模型特异"）

遮挡口径：把该单元区段替换为该源训练集的**平均波形**（真实基线，不是零）。

用法
----
python bench/faith_baselines.py
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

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
KS_ROAR = (1, 4)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12))


def occlude(X, edges, units, base):
    """把指定单元替换为基线波形。"""
    Z = np.array(X, copy=True)
    for i in units:
        a, b = edges[i], edges[i + 1]
        Z[:, a:b] = base[None, a:b]
    return Z


def restore(Z, orig, edges, units):
    """把指定单元恢复成原值（用于 insertion，从全遮挡往回补）。"""
    Z = np.array(Z, copy=True)
    for i in units:
        a, b = edges[i], edges[i + 1]
        Z[:, a:b] = orig[:, a:b]
    return Z


def curve_auc(pred, f_x, f_full_occ, K):
    """给定每一步的预测，算归一化曲线 AUC。"""
    span = float(np.mean(f_x) - np.mean(f_full_occ))
    if abs(span) < 1e-9:
        return np.nan
    c = [(float(np.mean(p)) - float(np.mean(f_full_occ))) / span for p in pred]
    return float(np.mean(c))


def make_mlp(seed):
    """与 law.model_factories 里 mlp 同结构，但种子可控（随机化检查需要换种子）。"""
    import torch
    import torch.nn as nn

    def f(Z, y):
        torch.manual_seed(seed)
        d = Z.shape[1]
        h = 64 if d < 16 else 128
        net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, 64),
                            nn.GELU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3 if d > 16 else 2e-3)
        Zt = torch.tensor(np.asarray(Z, np.float32))
        yt = torch.tensor(np.asarray(y, np.float32)).view(-1, 1)
        for _ in range(300 if d > 16 else 400):
            opt.zero_grad(); ((net(Zt) - yt) ** 2).mean().backward(); opt.step()
        net.eval()
        return lambda z: net(torch.tensor(np.asarray(z, np.float32))
                             ).detach().numpy().ravel()
    return f


def run_src(src, fac, seed=SEED):
    import probe_what as PW
    t0 = time.time()
    X, T = PW.load(src)
    y = T["SBP_a"].values.astype(np.float64)
    y = (y - y.mean()) / y.std()
    rs = np.random.RandomState(seed)
    ii = rs.permutation(len(y))
    tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te][:N_TEST], y[te][:N_TEST]
    Xbg = Xtr[:32]
    base = Xtr.mean(0)
    pred = fac(Xtr, ytr)
    r2_base = r2(yte, pred(Xte))
    rules = B.build_rules(K, Xtr, with_global=True)
    rows = []
    for rname, edges in rules.items():
        v = B.partition_v({"m": pred}, Xte, Xbg, edges, n_bg=N_BG, seed=seed)
        B.gate_efficiency(v["m"], K, f"{src}/{rname}")
        phi = B.sv_from_v(v["m"], K)
        order = np.argsort(-np.abs(phi).mean(0))          # 单元重要性排序
        f_all = pred(Xte)
        occ_all = occlude(Xte, edges, list(range(K)), base)
        f_occ_all = pred(occ_all)
        # deletion：逐步遮挡最重要的单元
        dele = []
        for j in range(1, K + 1):
            dele.append(pred(occlude(Xte, edges, list(order[:j]), base)))
        del_auc = curve_auc(dele, f_all, f_occ_all, K)
        # insertion：从全遮挡开始，按重要性把原值补回
        ins = []
        for j in range(1, K + 1):
            ins.append(pred(restore(occ_all, Xte, edges, list(order[:j]))))
        ins_auc = curve_auc(ins, f_all, f_occ_all, K)
        # ROAR / KAR
        roar, kar = {}, {}
        for k in KS_ROAR:
            top = list(order[:k])
            Xtr_o = occlude(Xtr, edges, top, base)
            Xte_o = occlude(Xte, edges, top, base)
            mo = fac(Xtr_o, ytr)
            roar[k] = r2_base - r2(yte, mo(Xte_o))
            rest = [i for i in range(K) if i not in top]
            Xtr_k = occlude(Xtr, edges, rest, base)
            Xte_k = occlude(Xte, edges, rest, base)
            mk = fac(Xtr_k, ytr)
            kar[k] = r2(yte, mk(Xte_k))
        # model randomization：换初始化重训，同一划分重算 Shapley
        pred2 = make_mlp(seed + 7919)(Xtr, ytr)           # 换初始化重训，同假设类
        v2 = B.partition_v({"m": pred2}, Xte, Xbg, edges, n_bg=N_BG, seed=seed)
        phi2 = B.sv_from_v(v2["m"], K)
        rand_r = float(pearsonr(phi.ravel(), phi2.ravel())[0])
        rows.append(dict(source=src, rule=rname, r2_base=r2_base,
                         del_auc=del_auc, ins_auc=ins_auc,
                         roar1=roar[1], roar4=roar[4],
                         kar1=kar[1], kar4=kar[4], rand_r=rand_r,
                         eff=B.eff_units(phi)))
        print(f"  [{src}] {rname:<11s} del={del_auc:+.3f} ins={ins_auc:+.3f} "
              f"roar1={roar[1]:+.3f} kar1={kar[1]:+.3f} rand_r={rand_r:+.3f}",
              flush=True)
    print(f"  [{src}] {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    from law import model_factories
    FAC = model_factories()
    rows = []
    for src in ("rad", "bra", "car", "ppg"):
        rows += run_src(src, FAC["mlp"])
    out = os.path.join(DATA, "faith_baselines.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
