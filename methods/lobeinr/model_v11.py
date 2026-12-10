"""Needlet v9: neural fODF field with a shared single-fiber response (closed-form Funk-Hecke).

Per voxel x the network outputs fODF SH coefficients f_lm(x) (even l <= 8, DIPY descoteaux07,
legacy=False, real symmetric orthonormal basis), an isotropic amplitude f_iso(x) >= 0 and an
optional S0 correction s0(x) around 1. The attenuation on shell s along unit direction g is

    A(g, q_s) = s0 * [ f_iso * exp(-q_s * D_iso) + sum_lm R_l(q_s) f_lm Y_lm(g) ]

R_l(q_s) = 2*pi * int_{-1}^{1} K_s(t) P_l(t) dt is the zonal kernel of a single-fiber response
(K_s(t) = exp(-b_s (l2 + (l1 - l2) t^2)), so int fODF = fiber fraction). R and D_iso are shared by
all voxels; R is learnable as a positive per-(shell, degree) rescale of its initialization, which
keeps the sign pattern of the tensor kernel. q = b / b_max, D_iso is in those units.

v9 additions: fixed per-shell isotropic attenuation tables (iso_table, e.g. dhollander GM/CSF responses) in place of
exp(-q D_iso); the b=0 signal (signal_b0) for fitting b0 volumes; an fODF peakedness prior (sparsity_penalty); and the
Rician expected magnitude (rician_mean) for a noise-floor-aware data term.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SH_ORDER = 8


def degrees(order: int = SH_ORDER) -> tuple[int, ...]:
    return tuple(range(0, order + 1, 2))


def sh_basis(dirs: np.ndarray, order: int = SH_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """(n, n_coef) descoteaux07 non-legacy basis at unit vectors, and the degree l of each coef."""
    from dipy.core.geometry import cart2sphere
    from dipy.reconst.shm import real_sh_descoteaux
    v = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    _, theta, phi = cart2sphere(v[:, 0], v[:, 1], v[:, 2])
    B, _, l_vals = real_sh_descoteaux(order, theta, phi, legacy=False)
    return B.astype(np.float32), l_vals.astype(int)


def response_zonal(evals: np.ndarray, b: float, n_quad: int = 64, order: int = SH_ORDER) -> np.ndarray:
    """R_l = 2 pi int K(t) P_l(t) dt for the axially symmetric tensor kernel at b-value b."""
    t, w = np.polynomial.legendre.leggauss(n_quad)
    l1, l2 = float(evals[0]), float(np.mean(evals[1:]))
    K = np.exp(-b * (l2 + (l1 - l2) * t ** 2))
    return np.array([2 * np.pi * np.sum(w * K * np.polynomial.legendre.Legendre.basis(l)(t)) for l in degrees(order)])


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


class HashGrid(nn.Module):
    """Pure-PyTorch multi-resolution hash encoding (Instant-NGP), trilinear interpolation.

    Levels whose (res+1)^3 vertices fit in the table are indexed densely (no collisions).
    """

    PRIMES = (1, 2654435761, 805459861)

    def __init__(self, n_levels: int = 16, n_feat: int = 2, log2_T: int = 19,
                 base_res: int = 16, finest_res: int = 256):
        super().__init__()
        self.n_levels, self.n_feat, self.T = n_levels, n_feat, 2 ** log2_T
        g = math.exp((math.log(finest_res) - math.log(base_res)) / max(n_levels - 1, 1))
        res = [int(math.floor(base_res * g ** lv)) for lv in range(n_levels)]
        sizes = [min(self.T, (r + 1) ** 3) for r in res]
        dense = [(r + 1) ** 3 <= self.T for r in res]
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.register_buffer("res", torch.tensor(res, dtype=torch.int64))
        self.register_buffer("sizes", torch.tensor(sizes, dtype=torch.int64))
        self.register_buffer("dense", torch.tensor(dense))
        self.register_buffer("offs", torch.tensor(offs, dtype=torch.int64))
        corners = torch.tensor([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)], dtype=torch.int64)
        self.register_buffer("corners", corners)
        self.table = nn.Parameter(torch.empty(int(sum(sizes)), n_feat).uniform_(-1e-4, 1e-4))
        self.out_dim = n_levels * n_feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = ((x.float() + 1) * 0.5).clamp(0, 1)                         # (V, 3)
        pos = u[:, None, :] * self.res[None, :, None].float()           # (V, L, 3)
        p0 = torch.minimum(pos.floor().long(), (self.res - 1)[None, :, None])
        w = pos - p0.float()                                            # (V, L, 3)
        c = p0[:, :, None, :] + self.corners[None, None]                # (V, L, 8, 3)
        r1 = (self.res + 1)[None, :, None]
        dense_idx = c[..., 0] + c[..., 1] * r1 + c[..., 2] * r1 * r1
        hashed = (c[..., 0] * self.PRIMES[0]) ^ (c[..., 1] * self.PRIMES[1]) ^ (c[..., 2] * self.PRIMES[2])
        idx = torch.where(self.dense[None, :, None], dense_idx, hashed % self.sizes[None, :, None])
        idx = idx + self.offs[None, :, None]
        feats = self.table[idx]                                         # (V, L, 8, F)
        cw = torch.where(self.corners[None, None].bool(), w[:, :, None, :], 1 - w[:, :, None, :]).prod(-1)
        return (feats * cw[..., None]).sum(2).reshape(x.shape[0], -1)


class FourierFeatures(nn.Module):
    """bridge: learn=True makes B a trainable parameter (as MSMT-CSD_INR Multi_Fod_NeSH); raw=False drops xyz."""

    def __init__(self, n: int = 128, sigma: float = 10.0, seed: int = 0, learn: bool = False, raw: bool = True,
                 init: str = "gen"):
        super().__init__()
        if init == "global":   # diagnosis FF_INIT=global: upstream Multi_Fod_NeSH draws randn(n, 3) * sigma from the global RNG
            B = (torch.randn(n, 3) * sigma).T.contiguous()
        else:
            g = torch.Generator().manual_seed(seed)
            B = torch.randn(3, n, generator=g) * sigma
        if learn:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)
        self.raw = raw
        self.out_dim = 2 * n + (3 if raw else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = 2 * math.pi * x @ self.B
        return torch.cat(([x] if self.raw else []) + [torch.sin(p), torch.cos(p)], -1)


class RawCoords(nn.Module):
    """No positional encoding: the MLP sees xyz directly (ablation)."""

    out_dim = 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class B0Encoder(nn.Module):
    """Same architecture as needlet_v7_paper/model_v7i.B0Encoder (5^3 b0 patch -> feature)."""

    def __init__(self, film_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1), nn.Flatten(),
            nn.Linear(32, film_dim), nn.ReLU(),
        )
        self.out_dim = film_dim

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.net(patches.unsqueeze(1))


class NeuralFODF(nn.Module):
    def __init__(self, cfg: dict, R_init: np.ndarray, shell_q: list[float], b_max: float,
                 iso_table: np.ndarray | None = None):
        """cfg keys: enc (hash|fourier), hash_*, fourier_*, use_b0, hidden, layers, learn_r, use_s0."""
        super().__init__()
        self.cfg = dict(cfg)
        if cfg["enc"] == "hash":
            self.enc = HashGrid(cfg["hash_levels"], cfg["hash_feat"], cfg["hash_log2t"],
                                cfg["hash_base"], cfg["hash_finest"])
        elif cfg["enc"] == "fourier":
            self.enc = FourierFeatures(cfg["fourier_n"], cfg["fourier_sigma"], learn=bool(cfg.get("ff_learn", 0)),
                                       raw=not cfg.get("ff_noraw", 0), init=cfg.get("ff_init", "gen"))
        else:
            self.enc = RawCoords()
        in_dim = self.enc.out_dim
        self.b0 = B0Encoder() if cfg["use_b0"] else None
        if self.b0 is not None:
            in_dim += self.b0.out_dim
        act = nn.SiLU if cfg.get("act", "silu") == "silu" else nn.ReLU
        layers: list[nn.Module] = []
        d = in_dim
        if cfg.get("share", 0) and cfg["layers"] >= 3:
            # MSMT-CSD_INR Multi_Fod_NeSH: [L1, ReLU] + [L2, ReLU] * (n - 2) (one shared module) + [L3, ReLU]
            h = cfg["hidden"]
            shared = nn.Linear(h, h)
            layers = [nn.Linear(d, h), act()] + [shared, act()] * (cfg["layers"] - 2) + [nn.Linear(h, h), act()]
            d = h
        else:
            for _ in range(cfg["layers"]):
                layers += [nn.Linear(d, cfg["hidden"]), act()]
                d = cfg["hidden"]
        self.mlp = nn.Sequential(*layers)
        self.order = cfg.get("sh_order", SH_ORDER)
        self.n_iso = cfg.get("n_iso", 1)
        _, l_vals = sh_basis(np.array([[0, 0, 1.0]]), self.order)
        self.n_coef = len(l_vals)
        self.head = nn.Linear(d, self.n_coef + self.n_iso + 1)
        if cfg.get("head_init", "small") == "small":
          nn.init.normal_(self.head.weight, std=1e-3)
          with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[0] = 0.6 / math.sqrt(4 * math.pi)             # fiber fraction ~0.6
            self.head.bias[self.n_coef:self.n_coef + self.n_iso] = math.log(math.expm1(0.3 / self.n_iso))
        self.register_buffer("deg_index", torch.tensor([degrees(self.order).index(l) for l in l_vals]))
        self.register_buffer("l_vals", torch.tensor(l_vals, dtype=torch.float32))
        self.register_buffer("R_init", torch.tensor(R_init, dtype=torch.float32))   # (S, 5)
        self.register_buffer("shell_q", torch.tensor(shell_q, dtype=torch.float32))
        # learn_r: 0 fixed, 1 per-(shell, degree) rescale, 2 one global rescale per shell
        r_shape = (self.R_init.shape[0], 1) if cfg["learn_r"] == 2 else tuple(self.R_init.shape)
        self.R_log = nn.Parameter(torch.zeros(r_shape), requires_grad=bool(cfg["learn_r"]))
        if self.n_iso == 1:
            self.log_diso = nn.Parameter(torch.tensor(math.log(3e-3 * b_max)))
        else:  # free water + a slow (GM-like) isotropic compartment
            init = [3e-3, 0.8e-3] + [0.3e-3] * (self.n_iso - 2)
            self.log_diso = nn.Parameter(torch.log(torch.tensor(init[:self.n_iso]) * b_max))
        # iso_table (S, n_iso): fixed attenuation of each isotropic compartment on each shell (b0 = 1).
        if iso_table is not None:
            assert iso_table.shape == (len(shell_q), self.n_iso), f"iso_table {iso_table.shape}"
            self.register_buffer("iso_table", torch.tensor(iso_table, dtype=torch.float32))
            self.log_diso.requires_grad_(False)
        else:
            self.iso_table = None
        nn_dirs = fibonacci_sphere(2 * cfg.get("n_nn", 300))
        nn_dirs = nn_dirs[nn_dirs[:, 2] >= 0]                            # fODF is antipodally symmetric
        self.register_buffer("B_nn", torch.from_numpy(sh_basis(nn_dirs, self.order)[0]))
        self.register_buffer("nn_dirs", torch.from_numpy(nn_dirs.astype(np.float32)), persistent=False)
        if cfg.get("nn_sphere", "fib300") == "rep724":   # diagnosis: upstream non-negativity sphere (full, 724 points)
            from dipy.data import get_sphere
            v = get_sphere(name="repulsion724").vertices
            self.register_buffer("B_nn_pen", torch.from_numpy(sh_basis(v, self.order)[0]), persistent=False)
        else:
            self.B_nn_pen = None

    def R(self) -> torch.Tensor:
        """(S, 5) kernel; the learnable rescale is bounded to exp(+-r_log_max) and keeps the init's sign."""
        lim = self.cfg.get("r_log_max", 0.0)
        bounded = lim > 0 and self.cfg["learn_r"] == 1
        scale = torch.exp(lim * torch.tanh(self.R_log)) if bounded else self.R_log.exp()
        return self.R_init * scale

    def forward(self, coords: torch.Tensor, b0_patch: torch.Tensor | None = None) -> dict:
        h = self.enc(coords)
        if self.b0 is not None:
            h = torch.cat([h, self.b0(b0_patch)], -1)
        out = self.head(self.mlp(h)).float()
        f = out[:, :self.n_coef]
        f_iso = F.softplus(out[:, self.n_coef:self.n_coef + self.n_iso])
        s0 = out[:, self.n_coef + self.n_iso:]
        s0 = (1 + 0.5 * torch.tanh(s0)) if self.cfg["use_s0"] else torch.ones_like(s0)
        return {"f": f, "f_iso": f_iso, "s0": s0}

    def signal(self, o: dict, shell: int, Y: torch.Tensor) -> torch.Tensor:
        """Attenuation (V, D) on shell index `shell` at directions with SH matrix Y (D, n_coef)."""
        Rl = self.R()[shell][self.deg_index]                            # (n_coef,)
        aniso = o["f"] @ (Y * Rl).T
        att = self.iso_table[shell] if self.iso_table is not None else torch.exp(-self.shell_q[shell] * self.log_diso.exp())
        iso = (o["f_iso"] * att).sum(-1, keepdim=True)
        return o["s0"] * (aniso + iso)

    def signal_b0(self, o: dict) -> torch.Tensor:
        """(V, 1) signal at b = 0 (every kernel is normalised to 1 there, so R_0(0) = 4 pi)."""
        return o["s0"] * (math.sqrt(4 * math.pi) * o["f"][:, :1] + o["f_iso"].sum(-1, keepdim=True))

    def sparsity_penalty(self, f: torch.Tensor) -> torch.Tensor:
        """Peakedness prior: mean L_1/2 quasi-norm of the amplitude profile normalised to unit mean, weighted by the
        voxel's (detached) fODF mass relative to the batch mean so near-isotropic / GM voxels are barely pushed."""
        a = F.relu(f @ self.B_nn.T)
        m = a.mean(-1, keepdim=True)
        prof = torch.sqrt(a / (m + 1e-6) + 1e-3).mean(-1)
        w = (m[:, 0] / (m.mean() + 1e-6)).detach().clamp(0, 2)
        return (prof * w).mean()

    def amp_at(self, f: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Per-row amplitude: f (V, n_coef) at per-row directions with SH rows B (V, K, n_coef) -> (V, K)."""
        return torch.einsum("vc,vkc->vk", f, B)

    def nonneg_penalty(self, f: torch.Tensor) -> torch.Tensor:
        if self.cfg.get("nn_mode", "v11") == "inr":
            # MSMT-CSD_INR compute_negative_signal: amplitudes below 0.1 x their mean, squared, summed over directions
            a = f @ (self.B_nn if self.B_nn_pen is None else self.B_nn_pen).T
            return F.relu(0.1 * a.mean(-1, keepdim=True) - a).pow(2).sum(-1).mean()
        return F.relu(-(f @ self.B_nn.T)).pow(2).mean()

    def lap_penalty(self, f: torch.Tensor) -> torch.Tensor:
        w = (self.l_vals * (self.l_vals + 1)) ** 2
        return (f.pow(2) * w).sum(-1).mean()


def rician_mean(mu: torch.Tensor, sigma: torch.Tensor, mode: int = 1) -> torch.Tensor:
    """E|M| of a Rician magnitude with underlying signal mu >= 0 and per-channel noise sigma (same units):
    sigma sqrt(pi/2) L_1/2(-mu^2 / 2 sigma^2), written with exponentially scaled Bessel functions."""
    mu = mu.clamp_min(0)
    if mode == 2:  # second-moment approximation: E[M^2] = S^2 + 2 sigma^2
        return torch.sqrt(mu ** 2 + 2 * sigma ** 2 + 1e-12)
    y = mu ** 2 / (4 * sigma ** 2)
    lag = (1 + 2 * y) * torch.special.i0e(y) + 2 * y * torch.special.i1e(y)
    return sigma * math.sqrt(math.pi / 2) * lag


def rician_nll(M: torch.Tensor, A: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Elementwise Rician negative log-likelihood of magnitude M >= 0 given noise-free amplitude A >= 0 and sigma
    (same units): -log(M / s^2) + (M^2 + A^2) / (2 s^2) - log I0(M A / s^2), with log I0(z) = log i0e(z) + z.
    The -log M term does not depend on A and is dropped for M == 0."""
    s2 = sigma ** 2
    z = M * A / s2
    return (-torch.log(M.clamp_min(1e-12)) * (M > 0) + torch.log(s2) + (M - A) ** 2 / (2 * s2)
            - torch.log(torch.special.i0e(z)))
