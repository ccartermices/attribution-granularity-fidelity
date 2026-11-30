"""两个一维波形生成模型：β-VAE 与 DDPM。

两者都只学"合法波形长什么样"，不看任何标签，因此可以当作无真值流形代理：
把一个混合波形送进模型，看它被"拉回"多少 —— 拉得越多，离流形越远。

接口
----
fit_vae(X) -> vae, vae.score(H) -> (d_global, d_per_sample)
fit_ddpm(X) -> ddpm, ddpm.score(H, t) -> (d_global, d_per_sample)
两者 score 都返回相对残差，分母用输入 H 自身的范数均值。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ VAE
def _blk(cin, cout, k=5, s=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, k // 2),
                         nn.GroupNorm(min(8, cout), cout), nn.SiLU())


class UNetVAE(nn.Module):
    """高分辨率 U-Net 型 beta-VAE。

    跳连是必须的：纯池化编码器会抹掉接缝这类高频信息，残差就被模型自身误差主导，
    再也测不出"离流形多远"。所以这里每一级降采样都把特征留给解码器。
    """
    def __init__(self, ch=32, z=16, beta=0.1):
        super().__init__()
        self.beta = beta
        self.e0 = _blk(1, ch)                 # 256
        self.e1 = _blk(ch, ch, s=2)           # 128
        self.e2 = _blk(ch, ch * 2, s=2)       # 64
        self.e3 = _blk(ch * 2, ch * 4, s=2)   # 32
        self.e4 = _blk(ch * 4, ch * 4, s=2)   # 16
        self.fc = nn.Linear(ch * 4 * 16, 2 * z)
        self.dfc = nn.Linear(z, ch * 4 * 16)
        self.ch, self.z = ch, z
        self.d3 = _blk(ch * 8, ch * 4, 3)
        self.d2 = _blk(ch * 6, ch * 2, 3)
        self.d1 = _blk(ch * 3, ch, 3)
        self.d0 = _blk(ch * 2, ch, 3)
        self.out = nn.Conv1d(ch, 1, 3, 1, 1)

    def _enc(self, x):
        h0 = self.e0(x)
        h1 = self.e1(h0)
        h2 = self.e2(h1)
        h3 = self.e3(h2)
        h4 = self.e4(h3)
        q = self.fc(h4.flatten(1))
        return q.chunk(2, -1), (h0, h1, h2, h3)

    def _dec(self, z, sk):
        h0, h1, h2, h3 = sk
        h = self.dfc(z).view(-1, self.ch * 4, 16)
        h = self.d3(torch.cat([_up(h, h3), h3], 1))
        h = self.d2(torch.cat([_up(h, h2), h2], 1))
        h = self.d1(torch.cat([_up(h, h1), h1], 1))
        h = self.d0(torch.cat([_up(h, h0), h0], 1))
        return self.out(h)

    def forward(self, x):
        (mu, lv), sk = self._enc(x)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std)
        return self._dec(z, sk), mu, lv

    @torch.no_grad()
    def recon(self, x):
        (mu, _), sk = self._enc(x)
        return self._dec(mu, sk)


def _up(h, ref):
    return F.interpolate(h, size=ref.shape[-1], mode="nearest")


def fit_vae(X, steps=3000, beta=0.1, seed=0, bs=128, ch=40, z=16, log=False):
    torch.manual_seed(seed)
    Xt = torch.tensor(np.asarray(X, np.float32)).unsqueeze(1).to(DEV)
    m = UNetVAE(ch, z, beta).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    n = len(Xt)
    for i in range(steps):
        idx = torch.randint(0, n, (bs,), device=DEV)
        xb = Xt[idx]
        xh, mu, lv = m(xb)
        rec = F.mse_loss(xh, xb)
        kld = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean() / X.shape[1]
        loss = rec + beta * kld
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if log and i % 500 == 0:
            print(f"    vae step {i} rec={rec.item():.6f} kld={kld.item():.6f}", flush=True)
    m.eval()
    return m


# ------------------------------------------------------------------ DDPM
class Fourier(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.register_buffer("w", torch.randn(dim // 2) * 1.0)
        self.dim = dim

    def forward(self, t):
        p = t[:, None] * self.w[None, :] * 2 * np.pi
        return torch.cat([p.sin(), p.cos()], 1)


class Blk(nn.Module):
    def __init__(self, cin, cout, temb, down=True):
        super().__init__()
        self.n1 = nn.GroupNorm(min(8, cin), cin)
        self.c1 = nn.Conv1d(cin, cout, 5, 2, 2) if down else nn.Conv1d(cin, cout, 3, 1, 1)
        self.n2 = nn.GroupNorm(min(8, cout), cout)
        self.c2 = nn.Conv1d(cout, cout, 3, 1, 1)
        self.f = nn.Linear(temb, cout * 2)
        if down:
            self.skip = nn.Conv1d(cin, cout, 1, 2)
        else:
            self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.f(e)[..., None].chunk(2, 1)
        h = h * (1 + s) + b
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    def __init__(self, ch=48, temb=128):
        super().__init__()
        self.fou = Fourier(temb)
        self.mlp = nn.Sequential(nn.Linear(temb, temb * 2), nn.SiLU(),
                                 nn.Linear(temb * 2, temb))
        self.inp = nn.Conv1d(1, ch, 3, 1, 1)
        self.d1 = Blk(ch, ch, temb, True)        # 256 -> 128
        self.d2 = Blk(ch, ch * 2, temb, True)    # 128 -> 64
        self.d3 = Blk(ch * 2, ch * 4, temb, True)  # 64 -> 32
        self.mid = Blk(ch * 4, ch * 4, temb, False)
        self.u3 = Blk(ch * 6, ch * 2, temb, False)   # 32 -> 64，接 h2
        self.u2 = Blk(ch * 3, ch, temb, False)       # 64 -> 128，接 h1
        self.u1 = Blk(ch * 2, ch, temb, False)       # 128 -> 256，接 h0
        self.out = nn.Conv1d(ch, 1, 3, 1, 1)

    def up(self, x, skip, blk, e):
        return blk(torch.cat([F.interpolate(x, scale_factor=2), skip], 1), e)

    def forward(self, x, t):
        e = self.mlp(self.fou(t))
        h0 = self.inp(x)
        h1 = self.d1(h0, e)
        h2 = self.d2(h1, e)
        h3 = self.d3(h2, e)
        m = self.mid(h3, e)
        y = self.up(m, h2, self.u3, e)
        y = self.up(y, h1, self.u2, e)
        y = self.up(y, h0, self.u1, e)
        return self.out(y + h0)


class DDPM:
    def __init__(self, net, T=200):
        self.net, self.T = net, T
        s = 0.008
        tt = torch.linspace(0, T, T + 1) / T
        f = torch.cos((tt + s) / (1 + s) * np.pi / 2) ** 2
        ab = (f / f[0]).clamp(1e-5, 0.9999)
        self.abar = ab[1:]
        self.beta = (1 - ab[1:] / ab[:-1]).clamp(1e-6, 0.999)

    def q(self, x0, t, eps):
        a = self.abar.to(x0.device)[t][:, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * eps

    @torch.no_grad()
    def x0_hat(self, x, t):
        """给定 x_t 和噪声水平 t，返回单步去噪估计 E[x_0 | x_t]。"""
        tt = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        eps = self.net(x, tt)
        a = self.abar.to(x.device)[tt][:, None, None]
        return (x - (1 - a).sqrt() * eps) / a.sqrt()

    def score(self, H, t=25, seed=0):
        """相对去噪残差：把 H 加噪到 t，单步去噪回来，量位移。"""
        Ht = torch.tensor(np.asarray(H, np.float32)).unsqueeze(1).to(DEV)
        g = torch.Generator(device=DEV).manual_seed(seed)
        eps = torch.randn(Ht.shape, generator=g, device=DEV)
        xt = self.q(Ht, torch.full((len(Ht),), t, device=DEV, dtype=torch.long), eps)
        x0 = self.x0_hat(xt, t).clamp(0, 1)
        d = (Ht - x0).flatten(1).norm(dim=1)
        return (d / Ht.flatten(1).norm(dim=1).mean()).cpu().numpy()


def fit_ddpm(X, steps=6000, seed=0, bs=64, ch=48, T=200, log=False):
    torch.manual_seed(seed)
    Xt = torch.tensor(np.asarray(X, np.float32)).unsqueeze(1).to(DEV)
    net = UNet1D(ch).to(DEV)
    dd = DDPM(net, T)
    ab = dd.abar.to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=0.1)
    n = len(Xt)
    for i in range(steps):
        idx = torch.randint(0, n, (bs,), device=DEV)
        x0 = Xt[idx]
        t = torch.randint(0, T, (bs,), device=DEV)
        eps = torch.randn_like(x0)
        a = ab[t][:, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        loss = F.mse_loss(net(xt, t), eps)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if log and i % 1000 == 0:
            print(f"    ddpm step {i} eps_mse={loss.item():.5f}", flush=True)
    net.eval()
    return dd
