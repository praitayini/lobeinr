"""Needlet v14: continuous orientation-field INR (technical note sec. 5) with K = 1, 2, 3 candidate fiber models.

coords -> encoding (Fourier features, optional coarse-to-fine unmasking; or the v11 hash grid) -> trunk (MLP or needlet
layers) -> for each candidate K: K lobes (direction u, fraction w >= 0, Watson kappa), 2 isotropic fractions and S0.
Lobes become an order-8 SH fODF by the addition theorem (lobes_v14.LobeSH) and the signal is the UNCHANGED v11 forward
model (NeuralFODF.R / signal / signal_b0: fixed per-shell kernel, isotropic terms, S0).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lobes_v14 import LobeSH, NeedletLayer, WatsonZonal
from model_v11 import NeuralFODF

KS = (1, 2, 3)
N_LOBES = sum(KS)
LOBE_K = [k for k in KS for _ in range(k)]


class ProgressiveFourier(nn.Module):
    """Gaussian Fourier features [x, sin 2 pi Bx, cos 2 pi Bx], B ~ N(0, sigma^2) sorted by |B|. set_progress(p) unmasks
    frequencies coarse-to-fine (a soft ramp over the sorted list, as Hendriks' progressive_emb); p >= 1 = all on."""

    def __init__(self, n: int = 256, sigma: float = 4.0, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(3, n, generator=g) * sigma
        B = B[:, torch.argsort(B.norm(dim=0))]
        self.register_buffer("B", B)
        self.register_buffer("mask", torch.ones(n))
        self.n = n
        self.out_dim = 2 * n + 3

    def set_progress(self, p: float) -> None:
        pos = p * self.n
        self.mask.copy_(torch.clamp(pos - torch.arange(self.n, device=self.mask.device, dtype=torch.float32), 0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = 2 * math.pi * x @ self.B
        return torch.cat([x, torch.sin(p) * self.mask, torch.cos(p) * self.mask], -1)


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class OrientationField(NeuralFODF):
    """cfg keys beyond v11: trunk (mlp | needlet), needlet_L, needlet_scale0, needlet_init, needlet_w0, fourier_prog,
    kappa_min, kappa_max, kappa_init, kappa_mode (free | global | fixed), lobe_dirs (LobeSH projection set size)."""

    def __init__(self, cfg: dict, R_init: np.ndarray, shell_q: list[float], b_max: float,
                 iso_table: np.ndarray | None = None):
        enc = cfg["enc"]
        super().__init__({**cfg, "enc": "raw" if enc == "pfourier" else enc}, R_init, shell_q, b_max, iso_table)
        self.cfg = dict(cfg)
        if enc == "pfourier":
            self.enc = ProgressiveFourier(cfg["fourier_n"], cfg["fourier_sigma"], cfg.get("ff_seed", 0))
        d = self.enc.out_dim
        layers: list[nn.Module] = []
        if cfg.get("trunk", "mlp") == "needlet":
            for i in range(cfg["layers"]):
                layers.append(NeedletLayer(d, cfg["hidden"], L=cfg.get("needlet_L", 4),
                                           scale0=cfg.get("needlet_scale0", 4.0), init=cfg.get("needlet_init", "note"),
                                           w0=cfg.get("needlet_w0", 1.0)))
                d = cfg["hidden"]
        else:
            act = nn.SiLU if cfg.get("act", "silu") == "silu" else nn.ReLU
            for _ in range(cfg["layers"]):
                layers += [nn.Linear(d, cfg["hidden"]), act()]
                d = cfg["hidden"]
        self.mlp = nn.Sequential(*layers)
        self.n_out_lobe = 5
        self.res_order = cfg.get("sh_res", 0)
        lv = self.l_vals.long()
        self.register_buffer("res_idx", torch.nonzero((lv >= 2) & (lv <= self.res_order)).flatten(), persistent=False)
        self.n_res = int(self.res_idx.numel())
        self.n_count = 3 if cfg.get("count_head", 0) else 0
        self.head = nn.Linear(d, N_LOBES * self.n_out_lobe + len(KS) * (self.n_iso + 1) + len(KS) * self.n_res + self.n_count)
        self.lobe_sh = LobeSH(self.order, cfg.get("lobe_dirs", 150))
        self.watson = WatsonZonal(self.order)
        self.kmin, self.kmax = math.log(cfg.get("kappa_min", 1.0)), math.log(cfg.get("kappa_max", 200.0))
        k0 = (math.log(cfg.get("kappa_init", 20.0)) - self.kmin) / (self.kmax - self.kmin)
        k0_raw = math.log(k0 / (1 - k0))
        self.kappa_mode = cfg.get("kappa_mode", "free")
        self.kappa_global = nn.Parameter(torch.tensor(k0_raw), requires_grad=self.kappa_mode == "global")
        g = torch.Generator().manual_seed(cfg.get("seed", 0) + 1234)
        with torch.no_grad():
            nn.init.normal_(self.head.weight, std=1e-3)
            self.head.bias.zero_()
            Wl = self.head.weight[:N_LOBES * 5].view(N_LOBES, 5, -1)
            bl = self.head.bias[:N_LOBES * 5].view(N_LOBES, 5)
            Wl[:, :3].normal_(0, 0.05, generator=g)
            bl[:, :3] = F.normalize(torch.randn(N_LOBES, 3, generator=g), dim=-1)
            for j, K in enumerate(LOBE_K):
                bl[j, 3] = _inv_softplus(0.6 / K)
            bl[:, 4] = k0_raw
            bi = self.head.bias[N_LOBES * 5:N_LOBES * 5 + len(KS) * (self.n_iso + 1)].view(len(KS), self.n_iso + 1)
            bi[:, :self.n_iso] = _inv_softplus(0.3 / self.n_iso)
        A = torch.zeros(len(KS), N_LOBES)
        for j, K in enumerate(LOBE_K):
            A[KS.index(K), j] = 1.0
        self.register_buffer("assign", A)

    def kappa(self, raw: torch.Tensor) -> torch.Tensor:
        if self.kappa_mode != "free":
            raw = self.kappa_global.expand_as(raw)
        return torch.exp(self.kmin + (self.kmax - self.kmin) * torch.sigmoid(raw))

    def lobes(self, coords: torch.Tensor) -> dict:
        h = self.mlp(self.enc(coords))
        out = self.head(h).float()
        V = out.shape[0]
        L = out[:, :N_LOBES * 5].view(V, N_LOBES, 5)
        n_iso_out = len(KS) * (self.n_iso + 1)
        iso = out[:, N_LOBES * 5:N_LOBES * 5 + n_iso_out].view(V, len(KS), self.n_iso + 1)
        r0 = N_LOBES * 5 + n_iso_out
        res = out[:, r0:r0 + len(KS) * self.n_res].view(V, len(KS), self.n_res)
        count_logits = out[:, r0 + len(KS) * self.n_res:] if self.n_count else None
        u = F.normalize(L[..., :3], dim=-1, eps=1e-6)
        w = F.softplus(L[..., 3])
        kappa = self.kappa(L[..., 4])
        f_iso = F.softplus(iso[..., :self.n_iso])
        s0 = iso[..., self.n_iso:]
        s0 = (1 + 0.5 * torch.tanh(s0)) if self.cfg["use_s0"] else torch.ones_like(s0)
        return {"u": u, "w": w, "kappa": kappa, "f_iso": f_iso, "s0": s0, "res": res, "count_logits": count_logits}

    def to_sh(self, lob: dict) -> torch.Tensor:
        """(V, len(KS), n_coef) fODF of each candidate model."""
        c = self.watson(lob["kappa"])                                    # (V, 6, n_deg)
        f_lobe = self.lobe_sh(lob["u"], lob["w"][..., None] * c)          # (V, 6, n_coef)
        f = torch.einsum("kj,vjc->vkc", self.assign, f_lobe)
        if self.n_res and "res" in lob:
            f = f.index_add(2, self.res_idx, lob["res"])
        return f

    def forward(self, coords: torch.Tensor, b0_patch: torch.Tensor | None = None) -> dict:
        lob = self.lobes(coords)
        f = self.to_sh(lob)
        V = f.shape[0]
        flat = {"f": f.reshape(V * len(KS), -1), "f_iso": lob["f_iso"].reshape(V * len(KS), -1),
                "s0": lob["s0"].reshape(V * len(KS), 1)}
        return {**lob, "f_K": f, "flat": flat}

    def signal_K(self, o: dict, shell: int, Y: torch.Tensor) -> torch.Tensor:
        """(V, len(KS), D) attenuation of every candidate model, by the v11 forward model."""
        V = o["f_K"].shape[0]
        return self.signal(o["flat"], shell, Y).view(V, len(KS), -1)

    def signal_b0_K(self, o: dict) -> torch.Tensor:
        V = o["f_K"].shape[0]
        return self.signal_b0(o["flat"]).view(V, len(KS))


def k_posterior(r: torch.Tensor, tau: float, alpha: float) -> torch.Tensor:
    """p(K | x) from per-voxel residual sums r (V, 3): softmax(-r / tau - alpha K)."""
    ks = torch.tensor(KS, dtype=r.dtype, device=r.device)
    return torch.softmax(-r / tau - alpha * ks, -1)


def k_loss(r: torch.Tensor, tau: float, alpha: float, mode: str) -> torch.Tensor:
    """Per-voxel loss in residual-sum units (tau x the FiberField NLL): soft = -tau log sum_K exp(-r_K / tau - alpha K),
    hard = r_K* + tau alpha K* for K* = argmin of that, sum = mean_K r_K (independent candidates, no selection)."""
    ks = torch.tensor(KS, dtype=r.dtype, device=r.device)
    z = -r / tau - alpha * ks
    if mode == "soft":
        return -tau * torch.logsumexp(z, -1)
    if mode == "hard":
        return -tau * z.max(-1).values
    if mode == "sum":
        return r.mean(-1)
    raise ValueError(mode)
