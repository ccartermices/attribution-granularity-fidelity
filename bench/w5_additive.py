"""W5：可解释建模——加性模型在四源真实数据上达到非线性上限。

要回答的问题
------------
主线论文的结论是"保真度由划分（单元）决定，不由模型决定"。要守住这个结论，
必须先排除一种反驳：**我们比的三个模型类（ridge / GBM / MLP）本身都不够强，
所以看起来是划分在起作用**。如果存在一个既强又可解释（归因可分解）的模型，
那么"划分不重要"的反驳就站不住。

第一版设计错误与修正（已实测，勿重犯）
----------------------------------------
初版把加性模型建在 3 个因果参数 φ=(r,d,w) 上，结果 rho 只有 0.409，远低于
GBM 上限 0.868。探查显示这是**信息不足**，不是模型不够强：

    GBM 在 256 维原始波形上   rho = 0.866
    GBM 在 37 维形态特征上     rho = 0.848
    GBM 在 3 维 φ 上           rho = 0.409

即 φ 三参数本身就丢掉了 SBP 的绝大部分信息，**任何**建在 φ 上的模型都不可能
达标。所以加性模型必须建在完整形态特征上；φ 版本保留为对照，用于回答
"如果单元就是因果参数会怎样"（对应论文 §2.3 的对照）。

做法
----
加性可解释模型（GAM 风格）：y = b0 + sum_j f_j(x_j)，每个 f_j 是该维的
样条展开（ridge 正则），在**特征**维度可分解。两种单元设定：

  * 设定 A（单元 = 形态特征，37 维）：加性模型在特征维度展开，归因按 Shapley
    精确计算（2^37 不可枚举，因此用抽样或对可分解模型用解析式，见下）。
  * 设定 B（单元 = 因果参数 φ，3 维）：作为对照，2^3 = 8 可精确枚举。

关键性质：**加性模型的 Shapley 值有解析式**。对 f(x) = sum_j f_j(x_j)，
v(S) = sum_{j in S} f_j(x_j) + sum_{j not in S} E_bg[f_j(bg_j)]，
Shapley 值 = f_j(x_j) - E_bg[f_j(bg_j)]，无需枚举联盟，且天然满足效率性
sum(phi) = f(x) - f(x_bg)。这一点由 J2 数值验证。

两种设定各自回答：
  A（特征加性）：一个强且可解释的模型，单元=特征。对比它在"波形窗口"单元上
     的对应物（W10 已测），检验结论是否只对自由模型成立。
  B（φ 加性）：单元=因果参数，归因可精确计算且可分解，是"理想可解释模型"
     的最强版本。若它也无法在细粒度划分上超过无约束模型，则结论稳固。

判据（预注册，先写后看）
------------------------
J1 预测力：设定 A 的 rho >= GBM 上限（rad 0.868 / bra 0.851 / car 0.858 /
   ppg 0.804）减去 0.02 容差。
J2 可分解性：解析 Shapley 的效率性残差相对误差 < 1e-8（构造保证，必须成立）。
J3 若 J1 与 J2 同时成立，则"划分决定保真度"无法用"模型不够强"解释。

不做什么
--------
不为超过 GBM 而在测试集上调参；超参只在训练集内 5 折 CV 选。
不引入任何 oracle 信息（不使用真实机制函数 g）。

用法
----
python bench/w5_additive.py
python bench/w5_additive.py --src rad --stage A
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

DATA = os.path.join(ROOT, "data")
SRC = ("rad", "bra", "car", "ppg")
GBM_CEIL = {"rad": 0.868, "bra": 0.851, "car": 0.858, "ppg": 0.804}
TOL = 0.02
N_WIN = 8


# ------------------------------------------------------------------ 数据
def load_src(src):
    import probe_what as PW
    X, T = PW.load(src)
    y = T["SBP_a"].values.astype(np.float64)
    mu, sd = y.mean(), y.std()
    return X, (y - mu) / sd


def morph_feats(X):
    """完整形态特征矩阵（与 scripts/pwfeat.seg_feats 一致，去掉常数列）。"""
    import pwfeat
    feats = [pwfeat.seg_feats(x) for x in X]
    names = list(feats[0].keys())
    V = np.array([[f.get(k, np.nan) for k in names] for f in feats], np.float32)
    V = np.where(np.isfinite(V), V, np.nanmedian(V, 0))
    keep = [j for j in range(V.shape[1]) if np.std(V[:, j]) > 1e-9]
    return V[:, keep], [names[j] for j in keep]


def phi_feats(X):
    A = G.phi(np.asarray(X, np.float64))
    return np.where(np.isfinite(A), A, np.nanmedian(A, 0))


# ------------------------------------------------------- 加性模型（样条 GAM）
class AdditiveSpline:
    """y = b0 + sum_j f_j(x_j)，f_j 为截断三次幂（hinge）样条展开 + ridge。

    样条基用中心化的截断幂：1, x, (x-k1)+^3, (x-k2)+^3, ...
    岭正则惩罚二阶导（曲率），这是 GAM 的标准做法，比惩罚系数本身更合理。
    """

    def __init__(self, n_knots=5, alpha=1.0, seed=0):
        self.n_knots = n_knots
        self.alpha = alpha
        self.seed = seed
        self.fitted_ = False

    @staticmethod
    def _basis(x, knots):
        x = np.asarray(x, np.float64)
        cols = [np.ones_like(x), x]
        for k in knots[1:-1]:
            cols.append(np.clip(x - k, 0, None) ** 3)
        return np.stack(cols, 1)

    def _pen(self, p, d):
        """对每维的样条系数做二阶差分惩罚（曲率正则）。

        每维基列为 [1, x, (x-k1)+^3, ...]，共 nb 列。
        二阶差分作用在列 2..nb-1 上（去掉截断与一次项），用 nb-2 个差分算子。
        """
        P = np.zeros((p, p))
        for j in range(d):
            nb = self.nb_[j]
            if nb < 4:
                continue
            # 曲率列是第 2..nb-1 列（nb-2 列），相邻三列构成一个二阶差分，
            # 因此差分算子数为 nb-3。
            ndiff = nb - 3
            D = np.zeros((ndiff, nb))
            for i in range(ndiff):
                D[i, i + 1] = 1.0
                D[i, i + 2] = -2.0
                D[i, i + 3] = 1.0
            off = self.off_[j]
            P[off:off + nb, off:off + nb] += D.T @ D
        return P

    def fit(self, Z, y):
        Z = np.asarray(Z, np.float64)
        y = np.asarray(y, np.float64)
        self.means_ = Z.mean(0)
        self.scales_ = np.where(Z.std(0) > 1e-9, Z.std(0), 1.0)
        Zs = (Z - self.means_) / self.scales_
        d = Z.shape[1]
        self.knots_, self.nb_, self.off_ = [], [], []
        off = 0
        for j in range(d):
            lo, hi = np.quantile(Zs[:, j], 0.02), np.quantile(Zs[:, j], 0.98)
            if not (np.isfinite(lo) and np.isfinite(hi)) or hi - lo < 1e-6:
                lo, hi = -1.0, 1.0
            ks = np.linspace(lo, hi, self.n_knots)
            self.knots_.append(ks)
            self.nb_.append(len(ks))
            self.off_.append(off)
            off += len(ks)
        Xd = self._design_raw(Zs)
        n, p = Xd.shape
        P = self._pen(p, d)
        lam = self.alpha * n * (P + 1e-3 * np.eye(p))
        lam[0, 0] = 0.0
        try:
            self.coef_ = np.linalg.solve(Xd.T @ Xd + lam, Xd.T @ y)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(Xd, y, rcond=None)[0]
        self.fitted_ = True
        return self

    def _design_raw(self, Zs):
        cols = []
        for j in range(Zs.shape[1]):
            cols.append(self._basis(Zs[:, j], self.knots_[j]))
        return np.concatenate(cols, 1)

    def _design(self, Z):
        Zs = (np.asarray(Z, np.float64) - self.means_) / self.scales_
        return self._design_raw(Zs)

    def predict(self, Z):
        return self._design(Z) @ self.coef_

    def parts(self, Z):
        """各维加性分量 (n, d)。"""
        Zs = (np.asarray(Z, np.float64) - self.means_) / self.scales_
        out = []
        for j in range(Zs.shape[1]):
            B = self._basis(Zs[:, j], self.knots_[j])
            off = self.off_[j]
            out.append(B @ self.coef_[off:off + B.shape[1]])
        return np.stack(out, 1)


def cv_select(Z, y, n_knots_grid=(3, 4, 5), alpha_grid=(0.03, 0.1, 0.3, 1.0),
              folds=5, seed=0):
    rs = np.random.RandomState(seed)
    idx = rs.permutation(len(y))
    parts = np.array_split(idx, folds)
    trials = []
    for nk in n_knots_grid:
        for al in alpha_grid:
            errs = []
            for f in range(folds):
                te = parts[f]
                tr = np.concatenate([parts[g] for g in range(folds) if g != f])
                m = AdditiveSpline(n_knots=nk, alpha=al).fit(Z[tr], y[tr])
                errs.append(np.mean((m.predict(Z[te]) - y[te]) ** 2))
            trials.append((nk, al, float(np.mean(errs))))
    trials.sort(key=lambda t: t[2])
    nk, al, _ = trials[0]
    return AdditiveSpline(n_knots=nk, alpha=al).fit(Z, y), trials


# -------------------------------------------- 加性模型的解析 Shapley 与分解
def additive_shapley(model, Z, Zbg):
    """加性模型的 Shapley 值（解析式，无需枚举联盟）。

    f(x) = b0 + sum_j f_j(x_j)，基线为背景样本在每个维上的期望：
        v(S) = b0 + sum_{j in S} f_j(x_j) + sum_{j not in S} E_bg[f_j(bg_j)]
    因此 phi_j = f_j(x_j) - E_bg[f_j(bg_j)]，且 sum(phi) = f(x) - f(x_bg)。
    """
    px = model.parts(Z)                       # (n, d)
    pb = model.parts(Zbg).mean(0)             # (d,)
    return px - pb[None, :]


def efficiency_resid(model, Z, Zbg, phi):
    """检查 sum(phi) == f(x) - f(x_bg)。"""
    fx = model.predict(Z)
    fbg = model.predict(Zbg).mean()
    lhs = phi.sum(axis=1)
    rhs = fx - fbg
    denom = np.maximum(np.abs(rhs), 1e-12)
    return float(np.max(np.abs(lhs - rhs) / denom)), float(lhs[0]), float(rhs[0])


# ------------------------------------------------------------------ 主流程
def run_stage(src, stage, args):
    X, y = load_src(src)
    rs = np.random.RandomState(0)
    ii = rs.permutation(len(y))
    tr, te = ii[:int(0.8 * len(y))], ii[int(0.8 * len(y)):]

    if stage == "A":
        Z, names = morph_feats(X)
        unit_desc = "morph_features"
    else:
        Z = phi_feats(X)
        names = ["r", "d", "w"]
        unit_desc = "phi_r_d_w"

    Ztr, Zte = Z[tr], Z[te]
    m, trials = cv_select(Ztr, y[tr], seed=0)
    pred = m.predict(Zte)
    rho = float(spearmanr(pred, y[te]).statistic)
    rmse = float(np.sqrt(np.mean((pred - y[te]) ** 2)))

    phi = additive_shapley(m, Zte[:64], Ztr[:32])
    resid, lhs0, rhs0 = efficiency_resid(m, Zte[:64], Ztr[:32], phi)

    # 归因稳定性：bootstrap 重采样下 top-1 特征的一致率
    boots = []
    for b in range(5):
        rsb = np.random.RandomState(1000 + b)
        ib = rsb.choice(len(Ztr), len(Ztr), replace=True)
        mb = AdditiveSpline(n_knots=m.n_knots, alpha=m.alpha).fit(Ztr[ib], y[tr][ib])
        pb = additive_shapley(mb, Zte[:64], Ztr[ib][:32])
        boots.append(np.argmax(pb, axis=1))
    boots = np.array(boots)
    top1 = np.argmax(phi, axis=1)
    top1_agr = float(np.mean([(boots == top1[None, :]).all(0).mean()]))

    return dict(src=src, stage=stage, units=unit_desc, n=len(y), n_feat=Z.shape[1],
                rho=rho, rmse=rmse, gbm_ceiling=GBM_CEIL[src],
                passes_J1=bool(rho >= GBM_CEIL[src] - TOL),
                eff_resid_rel=resid, passes_J2=bool(resid < 1e-8),
                eff_lhs=lhs0, eff_rhs=rhs0,
                top1_agr=top1_agr,
                n_knots=m.n_knots, alpha=m.alpha, cv_mse=trials[0][2],
                abs_phi_sum=float(np.abs(phi).sum(1).mean()),
                top1_name=names[int(np.bincount(top1).argmax())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--stage", default="AB", choices=["A", "B", "AB"])
    args = ap.parse_args()
    srcs = SRC if not args.src else (args.src,)
    stages = ("A", "B") if args.stage == "AB" else (args.stage,)

    rows = []
    for s in srcs:
        for st in stages:
            t0 = time.time()
            print(f"\n=== W5 {s} stage {st} ===", flush=True)
            try:
                r = run_stage(s, st, args)
            except Exception as e:
                import traceback
                print(f"  FAIL: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
                continue
            r["secs"] = round(time.time() - t0, 1)
            rows.append(r)
            print(f"  rho={r['rho']:.3f} (ceiling {r['gbm_ceiling']:.3f}) "
                  f"J1={r['passes_J1']} resid={r['eff_resid_rel']:.2e} "
                  f"J2={r['passes_J2']} top1agr={r['top1_agr']:.2f} "
                  f"[{r['secs']}s]", flush=True)

    out = os.path.join(DATA, "w5_additive.csv")
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"\nwrote {out}  ({len(rows)} rows)")
        for st in ("A", "B"):
            g = [r for r in rows if r["stage"] == st]
            if g:
                print(f"stage {st}: J1 {sum(r['passes_J1'] for r in g)}/{len(g)}, "
                      f"rho mean {np.mean([r['rho'] for r in g]):.3f}")
        print("J2 all pass:", all(r["passes_J2"] for r in rows))


if __name__ == "__main__":
    main()
