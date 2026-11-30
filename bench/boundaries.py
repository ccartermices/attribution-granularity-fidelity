"""解释单元**边界位置**实验（Stage 6）：把"粒度"与"位置"分开。

为什么必须重做
--------------
30 号稿发现窗口级（K=8 等分）保真度低于因果参数级（K=3），但那是**两个变量同时变**：
单元变粗了，边界也换了地方。要给出可操作的切分准则，必须固定 K 只动位置。

设计
----
固定 K，所有规则的内部边界都被限制在第 i 个槽的 ±半个槽内，因此**均衡度受控**：
* equal      边界恰在槽中心（不吸附，现行做法）
* snap_flat  吸附到槽内"最平点"（速度与曲率联合最小）
* jitter δ   在 snap_flat 上叠加 ±δ 均匀抖动（剂量-反应；δ 增大到半槽即饱和为槽内随机）
* snap_peak  吸附到槽内曲率最大点（反例：切在收缩峰上）
* glob_flat  全局贪心最平点，不受槽约束（不平衡对照，用于检验"均衡度"是否才是元凶）

度量
----
fid_r      模型精确 Shapley 与真函数精确 Shapley 在该划分下的相关（同一划分下比较，公平）
agree_bg   模型与真函数在**同一批** Shapley 混合点上的预测一致度（背景取平均）
dist       混合波形到合法脉搏波流形的相对距离（φ 投影残差）
top1       模型与真函数"最大归因单元"一致率
len_cv     单元长度的变异系数（均衡度混淆检查）

闸门
----
G0 效率性：Σφ 必须等于 v(N) − v(∅)（相对误差 < 1e-8）。这条闸门此前抓到过真值定义错误，
           本脚本对每一划分、每个函数都检查，任一失败即中止。

用法
----
python bench/boundaries.py --smoke
python bench/boundaries.py
"""
import argparse
import csv
import itertools
import os
import sys
import time
import warnings

import numpy as np
from scipy.stats import pearsonr

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gen as G            # noqa: E402
import run_bench as RB     # noqa: E402

DATA = os.path.join(ROOT, "data")
L = 256
JIT = (2, 4, 8, 16)          # 抖动幅度（点）
N_JIT_SEED = 2               # 每个抖动幅度取几个随机种子
N_SHUF = 8                   # 长度匹配置换的抽样次数（初版只用 2 次，两次结果
                             # 差 0.05，说明置换方差很大，必须多抽样才能当对照）


# ------------------------------------------------------------------ 剖面
def deriv_profile(Xref):
    """逐时刻 |x'| 与 |x''| 的跨样本均值。只用波形，不用标签，也不碰模型。"""
    Xref = np.atleast_2d(np.asarray(Xref, float))
    d1 = np.abs(np.gradient(Xref, axis=1))
    d2 = np.abs(np.gradient(np.gradient(Xref, axis=1), axis=1))
    return d1.mean(0), d2.mean(0)


def _z(v):
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) + 1e-12
    return (v - med) / mad


def flat_score(Xref):
    """低 = 局部平坦（既无速度也无曲率）。吸附点应取它的局部极小。"""
    c1, c2 = deriv_profile(Xref)
    return _z(c1) + _z(c2), c2


# ------------------------------------------------------------------ 边界规则
def slot_lo_hi(i, K, L=L):
    w = L / K
    lo = int(round(i * w - w / 2))
    hi = int(round(i * w + w / 2))
    return max(lo, 1), min(hi, L - 1)


def edges_equal(K, L=L):
    return np.array([int(round(i * L / K)) for i in range(K + 1)], int)


def edges_snap(K, score, sign=+1, L=L):
    """槽内吸附：sign=+1 取 score 最小（最平），sign=-1 取最大（曲率峰）。

    约束：每个单元长度 >= w/2（w = L/K），因此**均衡度受控**，不会出现长度为 2
    的退化单元。相邻槽共享端点，故必须带 min_len 递推，否则会出现长度 2 的单元
    （初版实测：K=8 时 snap_flat 产出 [80,82]，保真度被退化单元污染）。
    """
    w = L / K
    min_len = max(4, int(w // 2))
    e = [0]
    for i in range(1, K):
        c = i * w
        lo = max(int(np.floor(c - w / 2)), e[-1] + min_len)
        hi = min(int(np.ceil(c + w / 2)), L - (K - i) * min_len)
        if hi <= lo:
            e.append(int(lo))
            continue
        seg = score[lo:hi + 1]
        j = int(np.argmin(seg)) if sign > 0 else int(np.argmax(seg))
        e.append(int(lo + j))
    e.append(L)
    return np.array(e, int)


def edges_jitter(K, e0, delta, seed, L=L):
    """在给定边界上叠加 ±delta 均匀抖动，仍受槽与最小长度约束（均衡度受控）。"""
    if delta <= 0:
        return np.array(e0, int)
    w = L / K
    min_len = max(4, int(w // 2))
    rs = np.random.RandomState(seed)
    e = np.array(e0, int).copy()
    for i in range(1, K):
        c = i * w
        lo = max(int(np.floor(c - w / 2)), e[i - 1] + min_len, 1)
        hi = min(int(np.ceil(c + w / 2)), L - (K - i) * min_len)
        if hi < lo:
            e[i] = int(lo)
            continue
        e[i] = int(np.clip(e[i] + rs.randint(-delta, delta + 1), lo, hi))
    for i in range(1, K):                          # 单调化
        e[i] = max(e[i], e[i - 1] + min_len)
    e[-1] = L
    return e


def edges_global_flat(K, score, L=L):
    """不受槽约束的全局贪心最平点（不平衡对照）。e 内首元素固定为 0。"""
    order = np.argsort(score)
    min_len = max(4, L // (4 * K))
    e = [0]
    for t in order:
        t = int(t)
        if t < min_len or t > L - min_len:
            continue
        if all(abs(t - x) >= min_len for x in e):
            e.append(t)
        if len(e) == K:
            break
    while len(e) < K:                              # 不够就劈开最大的间隔
        gaps = [(e[i + 1] - e[i], i) for i in range(len(e) - 1)]
        g, i = max(gaps)
        e.insert(i + 1, e[i] + g // 2)
    return np.array(sorted(e) + [L], int)


def edges_shuffle_len(K, e0, seed, L=L):
    """长度匹配置换：单元长度与 e0 完全相同，只把长段随机重排到不同位置。

    这是**分离"位置"与"均衡度/有效粒度"的关键对照**。初版冒烟发现 glob_flat 把
    7 个边界全塞进平坦尾部（实际上接近"一个大单元"），保真度因此虚高；若不控制，
    "切在最平点更好"会被"单元更不均衡"或"有效单元更少"解释掉。
    """
    ln = np.diff(np.asarray(e0))
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(ln))
    if len(ln) > 1 and np.all(perm == np.arange(len(ln))):
        perm = np.roll(perm, 1)          # 避免恒等置换使对照退化为 snap_flat 本身
    e = np.r_[0, np.cumsum(ln[perm])].astype(int)
    e[-1] = L
    return e


def eff_units(a):
    """有效单元数：归属质量的参与比。接近 1 说明划分退化为单单元。"""
    p = np.abs(np.asarray(a, float))
    p = p / (p.sum(1, keepdims=True) + 1e-12)
    return float((1.0 / (p ** 2).sum(1)).mean())


def unit_lengths(edges):
    e = np.asarray(edges)
    return np.diff(e)


def len_cv(edges):
    v = unit_lengths(edges).astype(float)
    return float(v.std() / (v.mean() + 1e-12))


def build_rules(K, Xref, with_global=True):
    """返回 ordered dict: name -> edges。"""
    sc, curv = flat_score(Xref)
    out = {"equal": edges_equal(K)}
    e0 = edges_snap(K, sc, +1)
    out["snap_flat"] = e0
    for d in JIT:
        if d > L / (2 * K):                         # 超过半槽即已饱和，跳过
            continue
        for s in range(N_JIT_SEED):
            out[f"jit{d}_s{s}"] = edges_jitter(K, e0, d, seed=1000 + 37 * s + d)
    out["snap_peak"] = edges_snap(K, curv, -1)
    for s in range(N_SHUF):
        out[f"shuf{s}"] = edges_shuffle_len(K, e0, seed=5000 + 7919 * s)
    if with_global and K >= 4:
        out["glob_flat"] = edges_global_flat(K, sc)
    return out


# ------------------------------------------------------------------ 任意划分精确 Shapley
def _keep_vec(edges, S, K, L=L):
    keep = np.zeros(L, bool)
    for i in range(K):
        if (S >> i) & 1:
            keep[edges[i]:edges[i + 1]] = True
    return keep


def partition_v(preds, X, Xbg, edges, n_bg=12, seed=0):
    """一次构造混合点，同时评估全部函数。返回 name -> v(2^K, n)。"""
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(Xbg))
    bg = Xbg[rs.choice(len(Xbg), nb, replace=False)]
    n = len(X)
    K = len(edges) - 1
    tiles = np.tile(X, (nb, 1))
    bgt = np.repeat(bg, n, axis=0)
    v = {nm: np.zeros((2 ** K, n)) for nm in preds}
    for S in range(2 ** K):
        H = np.where(_keep_vec(edges, S, K), tiles, bgt)
        for nm, f in preds.items():
            v[nm][S] = np.asarray(f(H)).reshape(nb, n).mean(0)
    return v


def sv_from_v(v, K):
    """v(2^K, n) -> (n, K) 精确 Shapley。"""
    n = v.shape[1]
    wts = G._weights(K)
    out = np.zeros((n, K))
    full = np.arange(2 ** K)
    for i in range(K):
        bit = 1 << i
        Sw = full[(full & bit) == 0]
        s = np.array([bin(t).count("1") for t in Sw])
        out[:, i] = ((v[Sw | bit] - v[Sw]) * wts[s][:, None]).sum(0)
    return out


def gate_efficiency(v, K, tag=""):
    """G0：Σφ 必须等于 v(N) − v(∅)。"""
    phi = sv_from_v(v, K)
    tgt = v[2 ** K - 1] - v[0]
    rel = float(np.abs(phi.sum(1) - tgt).max() / (np.abs(tgt).std() + 1e-12))
    if rel > 1e-8:
        raise RuntimeError(f"G0 效率性失败 {tag}: rel={rel:.2e}")
    return rel


def manifold_dist(X, Xbg, edges, n_bg=4, seed=0):
    """混合波形到合法流形的相对距离（抽 单元/对/空/全 四类联盟）。"""
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(Xbg))
    bg = Xbg[rs.choice(len(Xbg), nb, replace=False)]
    K = len(edges) - 1
    masks = [0, 2 ** K - 1] + [1 << i for i in range(K)]
    masks += [(1 << i) | (1 << j) for i in range(K) for j in range(i + 1, K)]
    tiles = np.tile(X, (nb, 1))
    bgt = np.repeat(bg, len(X), axis=0)
    hs = [np.where(_keep_vec(edges, S, K), tiles, bgt) for S in masks]
    H = np.vstack(hs)
    P = np.column_stack([G.phi(H), np.zeros(len(H))])
    R = G.wave(P)
    return float(np.linalg.norm(H - R, axis=1).mean()
                 / (np.linalg.norm(H, axis=1).mean() + 1e-12))


# ------------------------------------------------------------------ 合成基准
def run_bench_synth(families, n_train=3000, n_test=240, Ks=(2, 4, 8),
                    n_bg=12, out_csv=None):
    from law import model_factories
    FAC = model_factories()
    rows = []
    for fam in families:
        t0 = time.time()
        D = RB.make_data(fam, n_train, n_test, seed=0)
        Xbg = D["Xtr"][:32]
        fw = RB.truth_wave_fn(fam, D["mu"], D["sd"])
        preds = {"truth": fw}
        for nm, fac in FAC.items():
            preds[nm] = fac(D["Xtr"], D["ytr"])
        print(f"\n=== {fam} ===", flush=True)

        for K in Ks:
            rules = build_rules(K, D["Xtr"])
            for rname, edges in rules.items():
                v = partition_v(preds, D["Xte"], Xbg, edges, n_bg=n_bg, seed=0)
                for nm in v:
                    gate_efficiency(v[nm], K, f"{fam}/{K}/{rname}/{nm}")
                truth = sv_from_v(v["truth"], K)
                dist = manifold_dist(D["Xte"], Xbg, edges, n_bg=4, seed=0)
                th_flat = v["truth"].ravel()
                eu = eff_units(truth)
                for nm in FAC:
                    a = sv_from_v(v[nm], K)
                    s = RB.score(a, truth)
                    agree = float(pearsonr(v[nm].ravel(), th_flat)[0])
                    rows.append(dict(
                        family=fam, K=K, rule=rname, model=nm,
                        fid_r=round(s["r_win"], 4), mae=s["mae"],
                        top1=s["top1"], agree_bg=round(agree, 4),
                        dist=round(dist, 4), len_cv=round(len_cv(edges), 4),
                        eff_units=round(eu, 3),
                        edges="|".join(str(int(x)) for x in edges)))
                    print(f"  K={K} {rname:<11s} {nm:<6s} "
                          f"fid={s['r_win']:+.3f} agree={agree:+.3f} "
                          f"eff={eu:.2f} dist={dist:.3f} cv={len_cv(edges):.2f}",
                          flush=True)
                _flush(rows, out_csv)
        print(f"  [{fam}] {time.time() - t0:.1f}s", flush=True)
    return rows


# ------------------------------------------------------------------ 真实数据
def run_real(srcs=("rad", "bra", "car", "ppg"), K=8, n_test=300, n_bg=10,
             out_csv=None, seed=0):
    from law import model_factories
    import probe_what as PW
    FAC = model_factories()
    rows = []
    for src in srcs:
        t0 = time.time()
        X, T = PW.load(src)
        y = T["SBP_a"].values.astype(np.float64)
        y = (y - y.mean()) / y.std()
        rs = np.random.RandomState(seed)
        ii = rs.permutation(len(y))
        tr = ii[:int(0.8 * len(y))]
        te = ii[int(0.8 * len(y)):]
        Xtr, ytr = X[tr], y[tr]
        Xte = X[te][:n_test]
        Xbg = Xtr[:32]
        preds = {nm: fac(Xtr, ytr) for nm, fac in FAC.items()}
        rules = build_rules(K, Xtr, with_global=True)
        print(f"\n=== {src} n={len(y)} K={K} seed={seed} ===", flush=True)
        for rname, edges in rules.items():
            v = partition_v(preds, Xte, Xbg, edges, n_bg=n_bg, seed=seed)
            for nm in v:
                gate_efficiency(v[nm], K, f"{src}/{rname}/{nm}")
            sv = {nm: sv_from_v(v[nm], K) for nm in v}
            ks = list(FAC)
            pr = [float(pearsonr(sv[a].ravel(), sv[b].ravel())[0])
                  for a, b in itertools.combinations(ks, 2)]
            t1 = [float((sv[a].argmax(1) == sv[b].argmax(1)).mean())
                  for a, b in itertools.combinations(ks, 2)]
            dist = manifold_dist(Xte, Xbg, edges, n_bg=4, seed=seed)
            eu = float(np.mean([eff_units(sv[nm]) for nm in ks]))
            rows.append(dict(source=src, K=K, rule=rname,
                             pair_r_mean=round(float(np.mean(pr)), 4),
                             pair_r_min=round(float(np.min(pr)), 4),
                             top1_mean=round(float(np.mean(t1)), 4),
                             dist=round(dist, 4), len_cv=round(len_cv(edges), 4),
                             eff_units=round(eu, 3),
                             edges="|".join(str(int(x)) for x in edges)))
            print(f"  {rname:<11s} pair_r={np.mean(pr):+.3f} "
                  f"(min {np.min(pr):+.3f}) top1={np.mean(t1):.2f} "
                  f"eff={eu:.2f} dist={dist:.3f} cv={len_cv(edges):.2f}",
                  flush=True)
            _flush(rows, out_csv)
        print(f"  [{src}] {time.time() - t0:.1f}s", flush=True)
    return rows


# ------------------------------------------------------------------ 工具
def _flush(rows, path):
    if not path or not rows:
        return
    keys = ["family", "K", "rule", "model", "fid_r", "mae", "top1",
            "agree_bg", "dist", "len_cv", "eff_units", "edges"]
    if "source" in rows[0]:
        keys = ["source", "K", "rule", "pair_r_mean", "pair_r_min",
                "top1_mean", "dist", "len_cv", "eff_units", "edges"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fams", default=",".join(G.FAMILIES))
    ap.add_argument("--Ks", default="2,4,8")
    ap.add_argument("--n-test", type=int, default=240)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()

    if a.smoke:
        p = os.path.join(DATA, "bound_smoke.csv")
        run_bench_synth(a.fams.split(",")[:1], n_train=1200, n_test=80,
                        Ks=(4,), out_csv=p)
        print(f"\n已写入 {p}", flush=True)
        return
    if a.real:
        p = os.path.join(DATA, "bound_real.csv")
        run_real(out_csv=p)
        print(f"\n已写入 {p}", flush=True)
        return
    p = os.path.join(DATA, "bound_synth.csv")
    run_bench_synth(a.fams.split(","), n_test=a.n_test,
                    Ks=tuple(int(x) for x in a.Ks.split(",")), out_csv=p)
    print(f"\n已写入 {p}", flush=True)


if __name__ == "__main__":
    main()
