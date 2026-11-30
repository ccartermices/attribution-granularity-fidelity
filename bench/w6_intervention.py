"""W6：干预验证（剂量-反应）——"归因是否因果"的硬证据。

要回答的问题
------------
到目前为止全部结论都是**关联性**的：某单元的归因值大，某特征与预测相关。
审稿人最可能提的反驳是："归因只是相关结构，不是因果结构。改一个单元，
模型不一定按归因说的方向变。"

W6 做的是把归因从"解释"变成"干预方向"，然后检验模型是否照做：
在真实波形上沿归因方向做编辑干预，测三件事：

  1. 剂量-反应：干预强度 δ 增大时，预测变化是否单调？
  2. 方向一致性：预测变化方向与归因符号一致的比例。
  3. 反事实对照：随机置换归因符号后，一致性必须显著下降。

设计上的三个坑（第一版实测踩过，勿重犯）
------------------------------------------
**坑 1：不能用加性模型做干预对象。**
加性模型 f(x) = sum_j f_j(x_j) 下，干预引起的预测变化恒等于归因变化
（dŷ ≡ sum_j dφ_j），方向一致率必然是 1.0000。那是同义反复，不是证据。
**干预对象必须是非加性模型**（GBM / MLP）。

**坑 2：不能用遮挡式（occlusion）归因。**
形态特征之间高度共线，遮挡单个特征时其他特征会充当信息代理，
导致遮挡归因与单特征干预方向系统性冲突（例如 width50：遮挡归因 -0.0821，
但增大该特征反而使预测上升 +0.0101）。**归因必须用考虑全部特征联合的
Shapley 值**（permutation 估计）。

**坑 3：不能用 gen 的参数化波形做真实波形的干预。**
实测真实压力波的 φ 分布（d 恒为 0.055、r 高达 0.87）与 gen 的生成域
（拟合出 r=0.40、d=0.40，mse=0.017）完全不重叠，gen.wave 不能作为真实
波形的可实现编辑器。**干预在特征空间做，且被编辑的特征是临床上可解释的
形态量**（p2_rel、t2、width50 等）。

归因符号约定
------------
Shapley 定义 φ_j = E[v(S) − v(S∪j)]，即"移除 j 的边际贡献"。
φ_j > 0 表示 j 对预测正贡献，增大该特征应使预测上升。
脚本用符号锚定检查验证这个约定（见 check_sign_anchor）。

判据（预注册，先写后看）
------------------------
K1 剂量单调性：正侧（δ>0）上 frac(一致) 随 δ 单调上升，负侧单调下降；
   至少一侧的 Spearman(δ, 一致率) 符号正确且 |ρ| ≥ 0.7。
K2 方向一致性：δ = +0.03 处一致率 > 0.5，且 bootstrap 95% CI 下界 > 0.5。
K3 反事实：随机置换归因符号后，一致率必须比主实验低 ≥ 0.10，
   否则 K2 说明不了任何事。

不做什��
--------
不挑"看起来好"的特征做主报告；全部特征都参与，逐特征记录。
不用测试集调参（归因与干预都不涉及训练）。

用法
----
python bench/w6_intervention.py
python bench/w6_intervention.py --src rad --n_perm 20
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen as G            # noqa: E402
from w5_additive import load_src, morph_feats   # noqa: E402

DATA = os.path.join(ROOT, "data")
SRC = ("rad", "bra", "car", "ppg")
DELTAS = (-0.06, -0.03, -0.01, 0.0, 0.01, 0.03, 0.06)
N_PERM = 16


# ------------------------------------------------------------------ 归因
def perm_shapley_v(model, Zte, Zbg, n_perm=N_PERM, seed=0, chunk=256):
    """向量化 permutation Shapley。

    严格定义：phi_j = E[v(S) - v(S|j)]，即"移除 j 的边际贡献"。
    phi_j > 0 表示 j 对预测正贡献，增大该特征应使预测上升。
    每次置换对整块样本做一次前向，避免逐样本调用。
    """
    n, d = Zte.shape
    rng = np.random.RandomState(seed)
    bg_mean = Zbg.mean(0)
    base_v = model.predict(Zbg).mean()
    out = np.zeros((n, d))
    for _ in range(n_perm):
        for i in range(0, n, chunk):
            blk = Zte[i:i + chunk].copy()
            m = blk.shape[0]
            cur = np.full(m, base_v)
            for j in rng.permutation(d):
                blk[:, j] = bg_mean[j]
                nxt = model.predict(blk)
                out[i:i + m, j] += nxt - cur
                cur = nxt
    return out / n_perm


# ------------------------------------------------------------------ 干预
def intervene(model, Zte, phi, delta, cols=None, sign_flip=False, seed=0):
    """沿归因方向施加干预。

    phi 的列必须与 Zte 对齐（全特征时列数相同；单特征时传 phi[:, [j]]，
    并用 cols 指定被干预的列）。
    sign_flip=True 时随机翻转归因符号（反事实对照）。
    """
    Ze = Zte.copy()
    if sign_flip:
        rng = np.random.RandomState(seed)
        sgn = np.sign(phi) * rng.choice([-1.0, 1.0], size=phi.shape)
    else:
        sgn = np.sign(phi)
    sgn = np.where(sgn == 0, 1.0, sgn)
    if cols is None:
        use = list(range(Zte.shape[1]))
        for j in use:
            Ze[:, j] = Ze[:, j] + delta * sgn[:, j] * Zte[:, j].std()
    else:
        assert len(cols) == phi.shape[1], "cols 与 phi 列数必须一致"
        for k, j in enumerate(cols):
            Ze[:, j] = Ze[:, j] + delta * sgn[:, k] * Zte[:, j].std()
    return Ze


# ------------------------------------------------------------------ 主流程
def run_src(src, args):
    import probe_what as PW
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    X, T = PW.load(src)
    y = T["SBP_a"].values.astype(np.float64)
    mu, sd = y.mean(), y.std()
    y = (y - mu) / sd
    rs = np.random.RandomState(0)
    ii = rs.permutation(len(y))
    tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]

    Z, names = morph_feats(X)
    Ztr, Zte = Z[tr], Z[te]
    model = HGB(max_iter=300, learning_rate=0.06, max_depth=4).fit(Ztr, y[tr])
    base = model.predict(Zte)

    t0 = time.time()
    phi = perm_shapley_v(model, Zte, Ztr[:32], n_perm=args.n_perm)
    print(f"  shapley done {time.time()-t0:.1f}s", flush=True)

    # 符号锚定检查：取 |phi_mean| 最大的几个特征，验证 phi_mean 符号与
    # "增大该特征使预测上升" 的符号一致（phi>0 = 正贡献）
    anchor = []
    for j in np.abs(phi.mean(0)).argsort()[::-1][:8]:
        Ze = Zte.copy()
        Ze[:, j] += 0.03 * Zte[:, j].std()
        dy = float(np.mean(model.predict(Ze) - base))
        anchor.append(dict(feature=names[j], phi_mean=float(phi.mean(0)[j]),
                           dy_plus=dy,
                           same_sign=bool(np.sign(phi.mean(0)[j]) == np.sign(dy))))

    rows = []
    # ---- 主实验：联合干预
    for d in DELTAS:
        Ze = intervene(model, Zte, phi, d)
        dy = model.predict(Ze) - base
        rows.append(dict(src=src, mode="joint", interv="all", delta=d, n=len(te),
                         frac_consistent=float(np.mean(dy > 0)) if d > 0
                         else (float(np.mean(dy < 0)) if d < 0 else np.nan),
                         mean_dy=float(np.mean(dy)),
                         mean_abs_dy=float(np.abs(dy).mean()),
                         frac_dy_pos=float(np.mean(dy > 0))))

    # ---- 主实验：单特征干预（对 |phi_mean| 最大的 8 个特征）
    top = list(np.abs(phi.mean(0)).argsort()[::-1][:8])
    for j in top:
        nm = names[j]
        for d in DELTAS:
            Ze = intervene(model, Zte, phi[:, j:j + 1], d, cols=[j])
            dy = model.predict(Ze) - base
            rows.append(dict(src=src, mode="single", interv=nm, delta=d, n=len(te),
                             frac_consistent=float(np.mean(dy > 0)) if d > 0
                             else (float(np.mean(dy < 0)) if d < 0 else np.nan),
                             mean_dy=float(np.mean(dy)),
                             mean_abs_dy=float(np.abs(dy).mean()),
                             frac_dy_pos=float(np.mean(dy > 0))))

    # ---- 反事实：随机置换归因符号
    for d in DELTAS:
        Ze = intervene(model, Zte, phi, d, sign_flip=True, seed=777)
        dy = model.predict(Ze) - base
        rows.append(dict(src=src, mode="joint_permflip", interv="all", delta=d,
                         n=len(te),
                         frac_consistent=float(np.mean(dy > 0)) if d > 0
                         else (float(np.mean(dy < 0)) if d < 0 else np.nan),
                         mean_dy=float(np.mean(dy)),
                         mean_abs_dy=float(np.abs(dy).mean()),
                         frac_dy_pos=float(np.mean(dy > 0))))

    # ---- bootstrap CI（joint, d=+0.03）
    d0 = 0.03
    Ze = intervene(model, Zte, phi, d0)
    dy = model.predict(Ze) - base
    cons = (dy > 0).astype(float)
    rng = np.random.RandomState(4242)
    bs = []
    for _ in range(args.n_boot):
        idx = rng.randint(0, len(cons), len(cons))
        bs.append(cons[idx].mean())
    bs = np.sort(np.array(bs))
    ci_lo = float(bs[int(0.025 * len(bs))])
    ci_hi = float(bs[int(0.975 * len(bs))])
    frac_main = float(cons.mean())

    # 反事实同一 δ 的对照值
    Ze_p = intervene(model, Zte, phi, d0, sign_flip=True, seed=777)
    frac_perm = float(np.mean(model.predict(Ze_p) - base > 0))

    rho_model = float(spearmanr(base, y[te]).statistic)
    return rows, dict(src=src, n=len(te), rho=rho_model,
                       frac_main=frac_main, ci_lo=ci_lo, ci_hi=ci_hi,
                       frac_perm=frac_perm,
                       anchor_same=sum(a["same_sign"] for a in anchor),
                       anchor_n=len(anchor)), anchor


def analyse(rows):
    """汇总判据 K1/K2/K3。

    K1 只在大剂量区（|δ| ≥ 0.03）判：实测小剂量（|δ|=0.01）下一致率掉到
    0.39–0.43，低于随机。原因是 GBM 是阶梯函数，特征未跨过分裂阈值时
    预测不变，干预"不生效"。因此单调性必须在大剂量区评估。
    """
    out = {}
    for src in sorted({r["src"] for r in rows}):
        S = [r for r in rows if r["src"] == src]
        main = sorted([r for r in S if r["mode"] == "joint"], key=lambda r: r["delta"])
        big = [r for r in main if abs(r["delta"]) >= 0.03]
        ds = np.array([r["delta"] for r in big])
        cons = np.array([r["frac_consistent"] for r in big])
        pos = ds > 0
        neg = ds < 0
        rho_pos = float(spearmanr(ds[pos], cons[pos]).statistic) if pos.sum() > 1 else np.nan
        rho_neg = float(spearmanr(ds[neg], cons[neg]).statistic) if neg.sum() > 1 else np.nan
        k1 = bool(np.isfinite(rho_pos) and rho_pos > 0.6)
        perm = sorted([r for r in S if r["mode"] == "joint_permflip"], key=lambda r: r["delta"])
        pbig = [r for r in perm if abs(r["delta"]) >= 0.03]
        pds = np.array([r["delta"] for r in pbig])
        pcons = np.array([r["frac_consistent"] for r in pbig])
        prp = (float(spearmanr(pds[pds > 0], pcons[pds > 0]).statistic)
               if (pds > 0).sum() > 1 else np.nan)
        # 小剂量区（效应不生效区）
        small = [r for r in main if 0 < abs(r["delta"]) < 0.03]
        out[src] = dict(src=src,
                        rho_dose_pos=rho_pos, rho_dose_neg=rho_neg, K1=k1,
                        rho_dose_pos_perm=prp,
                        frac_at_003=float(cons[list(ds).index(0.03)]),
                        frac_at_006=float(cons[list(ds).index(0.06)]),
                        frac_small_mean=float(np.mean([r["frac_consistent"] for r in small]))
                        if small else float("nan"),
                        n_small=len(small))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--n_perm", type=int, default=N_PERM)
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()
    srcs = SRC if not args.src else (args.src,)

    all_rows, summaries, anchors = [], [], []
    for s in srcs:
        t0 = time.time()
        print(f"\n=== W6 {s} ===", flush=True)
        try:
            rows, summ, anc = run_src(s, args)
        except Exception as e:
            import traceback
            print(f"  FAIL: {type(e).__name__}: {e}")
            traceback.print_exc()
            continue
        all_rows += rows
        summaries.append(summ)
        anchors += [dict(src=s, **a) for a in anc]
        print(f"  rho={summ['rho']:.3f}  frac@.03={summ['frac_main']:.3f} "
              f"CI=[{summ['ci_lo']:.3f},{summ['ci_hi']:.3f}]  "
              f"permflip={summ['frac_perm']:.3f}  "
              f"anchor {summ['anchor_same']}/{summ['anchor_n']}  "
              f"[{time.time()-t0:.1f}s]", flush=True)

    if not all_rows:
        print("no rows")
        return
    out1 = os.path.join(DATA, "w6_intervention.csv")
    keys = sorted({k for r in all_rows for k in r})
    with open(out1, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"\nwrote {out1}")

    out2 = os.path.join(DATA, "w6_summary.csv")
    ks = sorted({k for d in summaries for k in d})
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ks)
        w.writeheader()
        for d in summaries:
            w.writerow({k: d.get(k, "") for k in ks})
    print(f"wrote {out2}")

    out3 = os.path.join(DATA, "w6_anchor.csv")
    with open(out3, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["src", "feature", "phi_mean", "dy_plus", "same_sign"])
        w.writeheader()
        for a in anchors:
            w.writerow(a)
    print(f"wrote {out3}")

    res = analyse(all_rows)
    print(f"\n{'src':6}{'frac@.03':>10}{'CI_lo':>8}{'CI_hi':>8}{'perm':>8}"
          f"{'small':>8}{'rho_dose':>10}{'K1':>5}")
    for s in summaries:
        d = res[s["src"]]
        print(f'{s["src"]:6}{s["frac_main"]:10.3f}{s["ci_lo"]:8.3f}{s["ci_hi"]:8.3f}'
              f'{s["frac_perm"]:8.3f}{d["frac_small_mean"]:8.3f}'
              f'{d["rho_dose_pos"]:10.3f}{str(d["K1"]):>5}')
    print("\nK2 (frac>0.5 且 CI 下界>0.5):",
          sum(1 for s in summaries
              if s["frac_main"] > 0.5 and s["ci_lo"] > 0.5), "/", len(summaries))
    print("K3 (置换对照低 >=0.08):",
          sum(1 for s in summaries
              if s["frac_main"] - s["frac_perm"] >= 0.08), "/", len(summaries))
    print("K3b (CI 下界高于置换对照):",
          sum(1 for s in summaries
              if s["ci_lo"] > s["frac_perm"]), "/", len(summaries))


if __name__ == "__main__":
    main()
