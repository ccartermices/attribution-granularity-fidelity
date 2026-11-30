"""生成模型流形代理：VAE / 扩散 能否救回真实数据上的无真值判据。

预注册见 PREREG_manifold_gen.md。本脚本只做该文件里固定的代理与统计量。

流程（每源）
-----------
1. 80/20 划分（与 boundaries.run_real 完全一致，seed 0）
2. 只用训练集波形训练 β-VAE 与 DDPM（不看标签）
3. 对 bound_real.csv 里该源的 20 种划分，构造同一批混合波形
4. 算五种代理：d_vae / d_dif / d_pca（全局）与各自的 seam 版本，外加 seam_jump
5. 写 manifold_gen_real.csv

用法
----
python bench/manifold_gen.py --smoke
python bench/manifold_gen.py
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import boundaries as B       # noqa: E402

DATA = os.path.join(ROOT, "data")
K = 8
N_BG = 4
N_SAMP = 200
SEAM_W = 8
SEED = 0
SRCS = ("rad", "bra", "car", "ppg")


# ------------------------------------------------------------------ 混合集
def parse_edges(s):
    return np.array([int(x) for x in str(s).split("|")], int)


def hybrid_subset(X, Xbg, edges, n_bg=N_BG, seed=SEED):
    """与 boundaries.manifold_dist 完全一致的混合波形集合。"""
    rs = np.random.RandomState(seed)
    nb = min(n_bg, len(Xbg))
    bg = Xbg[rs.choice(len(Xbg), nb, replace=False)]
    k = len(edges) - 1
    masks = [0, 2 ** k - 1] + [1 << i for i in range(k)]
    masks += [(1 << i) | (1 << j) for i in range(k) for j in range(i + 1, k)]
    tiles = np.tile(X, (nb, 1))
    bgt = np.repeat(bg, len(X), axis=0)
    return np.vstack([np.where(B._keep_vec(edges, S, k), tiles, bgt) for S in masks])


def seam_mask(edges, w=SEAM_W, L=256):
    m = np.zeros(L, bool)
    for b in edges[1:-1]:
        m[max(0, b - w):min(L, b + w)] = True
    return m


# ------------------------------------------------------------------ 残差场
def _torch():
    import torch
    return torch


def vae_field(vae, H, bs=4096):
    """返回 (n, L) 逐点重构残差 h - R(h)。"""
    torch = _torch()
    import genmodels as GM
    out = []
    with torch.no_grad():
        for i in range(0, len(H), bs):
            xb = torch.tensor(np.asarray(H[i:i + bs], np.float32)).unsqueeze(1).to(GM.DEV)
            out.append((xb - vae.recon(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def dif_field(dd, H, t, seed=SEED, bs=4096, n_draw=4):
    """返回 (n, L) 逐点去噪位移 h - E[x0|h_t]。

    噪声种子全部固定，结果可复现；n_draw 次抽样取平均只是降低方差，
    估计量仍是同一批 t 上的一步去噪后验均值。
    """
    torch = _torch()
    import genmodels as GM
    out = []
    with torch.no_grad():
        for i in range(0, len(H), bs):
            xb = torch.tensor(np.asarray(H[i:i + bs], np.float32)).unsqueeze(1).to(GM.DEV)
            acc = torch.zeros_like(xb)
            for d in range(n_draw):
                g = torch.Generator(device=GM.DEV).manual_seed(seed * 1000003 + i * 17 + d)
                eps = torch.randn(xb.shape, generator=g, device=GM.DEV)
                tt = torch.full((len(xb),), t, device=GM.DEV, dtype=torch.long)
                xt = dd.q(xb, tt, eps)
                acc += dd.x0_hat(xt, t)
            out.append((xb - acc / n_draw).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def pca_field(Xtr, H, q=30):
    mu = Xtr.mean(0)
    _, _, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    V = Vt[:q].T
    return (H - mu) - ((H - mu) @ V) @ V.T


def resid(x, field, mask=None):
    """相对残差：掩码内的 L2 均值 / 该批波形的 L2 均值。"""
    if mask is not None:
        f = field * mask[None, :]
        num = np.linalg.norm(f, axis=1).mean()
        den = np.linalg.norm(x * mask[None, :], axis=1).mean()
    else:
        num = np.linalg.norm(field, axis=1).mean()
        den = np.linalg.norm(x, axis=1).mean()
    return float(num / (den + 1e-12))


def seam_ref(field_real, x_real, mask):
    """同一窗口、同一模型在留出真实样本上的残差，作为 seam 归一化基准。"""
    return resid(x_real, field_real, mask)


def seam_jump(H, edges, ref_med):
    """逐样本接缝跳变：真实 |x[b]-x[b-1]| 除以该源真实样本相邻差的中位绝对值。"""
    js = [np.abs(H[:, b] - H[:, b - 1]) for b in edges[1:-1]]
    return float(np.mean([j.mean() for j in js]) / (ref_med + 1e-12))


# ------------------------------------------------------------------ 主流程
def run_src(src, n_vae=8000, n_ddpm=12000, smoke=False):
    import probe_what as PW
    import genmodels as GM
    t0 = time.time()
    X, T = PW.load(src)
    rs = np.random.RandomState(SEED)
    ii = rs.permutation(len(X))
    tr, te = ii[:int(0.8 * len(X))], ii[int(0.8 * len(X)):]
    Xtr = X[tr]
    Xte = X[te][:N_SAMP]
    Xref = X[te]                       # 留出真实样本，仅用于 seam 归一化与跳变基准
    Xbg = Xtr[:32]
    if smoke:
        Xtr = Xtr[:800]
        n_vae, n_ddpm = 300, 400

    vae = GM.fit_vae(Xtr, steps=n_vae, seed=SEED)
    dd = GM.fit_ddpm(Xtr, steps=n_ddpm, seed=SEED)
    print(f"  [{src}] 生成模型训练完成 {time.time() - t0:.0f}s", flush=True)

    f_vae_r = vae_field(vae, Xref)
    f_d25_r = dif_field(dd, Xref, 25)
    f_d75_r = dif_field(dd, Xref, 75)
    f_pca_r = pca_field(Xtr, Xref)
    floor = dict(floor_vae=resid(Xref, f_vae_r),
                 floor_dif25=resid(Xref, f_d25_r),
                 floor_dif75=resid(Xref, f_d75_r),
                 floor_pca=resid(Xref, f_pca_r))
    floor["floor_dif"] = 0.5 * (floor["floor_dif25"] + floor["floor_dif75"])
    print(f"  [{src}] 真实留出残差（检测器噪声底）：" +
          " ".join(f"{k[6:]}={v:.5f}" for k, v in floor.items()), flush=True)
    ref_dx = float(np.median(np.abs(np.diff(Xref, axis=1))))

    df = pd.read_csv(os.path.join(DATA, "bound_real.csv"))
    rows = []
    for _, r in df[df.source == src].iterrows():
        edges = parse_edges(r.edges)
        H = hybrid_subset(Xte, Xbg, edges)
        m = seam_mask(edges)
        fh_v = vae_field(vae, H)
        fh_25 = dif_field(dd, H, 25)
        fh_75 = dif_field(dd, H, 75)
        fh_p = pca_field(Xtr, H)
        row = dict(
            source=src, rule=r.rule, K=int(r.K),
            pair_r=float(r.pair_r_mean), top1=float(r.top1_mean),
            eff=float(r.eff_units), len_cv=float(r.len_cv),
            dist_param=float(r.dist),
            d_vae=resid(H, fh_v),
            d_vae_seam=resid(H, fh_v, m) / (seam_ref(f_vae_r, Xref, m) + 1e-12),
            d_dif25=resid(H, fh_25),
            d_dif75=resid(H, fh_75),
            d_dif=0.5 * (resid(H, fh_25) + resid(H, fh_75)),
            d_dif_seam=(0.5 * (resid(H, fh_25, m) + resid(H, fh_75, m))
                        / (0.5 * (seam_ref(f_d25_r, Xref, m)
                                  + seam_ref(f_d75_r, Xref, m)) + 1e-12)),
            d_pca=resid(H, fh_p),
            d_pca_seam=resid(H, fh_p, m) / (seam_ref(f_pca_r, Xref, m) + 1e-12),
            seam_jump=seam_jump(H, edges, ref_dx),
            **floor,
        )
        rows.append(row)
        print(f"  [{src}] {r.rule:<11s} vae={row['d_vae']:.4f} "
              f"seam={row['d_vae_seam']:.3f} dif={row['d_dif']:.4f} "
              f"jump={row['seam_jump']:.3f} | pair_r={row['pair_r']:.3f}", flush=True)
    print(f"  [{src}] 全部 {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--srcs", default=",".join(SRCS))
    a = ap.parse_args()
    rows = []
    for s in a.srcs.split(","):
        rows += run_src(s, smoke=a.smoke)
    out = os.path.join(DATA, "manifold_gen_real%s.csv" % ("_smoke" if a.smoke else ""))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
