"""Differentiable rank-K lobe decomposition of an order-8 SH fODF (lobe_slots idea 2).

The order-8 even SH function is a homogeneous degree-8 polynomial p(x) on R^3 (45 monomials <-> 45 SH coefficients, a
fixed linear map T), so value, gradient and Hessian on the sphere are exact and cheap. Per voxel, greedy deflation:
  1. init = argmax of the residual on a fixed hemisphere grid (no gradient: a discrete choice);
  2. DEC_IT unrolled safeguarded Riemannian Newton ascent steps on the residual (gradients flow through every step);
  3. lobe = band-limited Watson: amplitude A = residual value at the peak; kappa from the normalised curvature
     -tr(Hess_tangent) / (2 A) through a monotone lookup of the same quantity for the order-8 Watson (WatsonZonal);
     mass w = A / h_kappa(1) (h = unit-mass order-8 Watson, so w is a WM signal fraction as in model B); w = 0 if A <= 0;
  4. residual -= lobe SH (LobeSH, exact); repeat for K lobes; then DEC_REF Gauss-Seidel passes re-estimate each lobe on
     the fODF minus the other lobes, starting from its current direction (removes the overlap bias of greedy deflation).
Returns u (V, K, 3) gradient frame, w (V, K) >= 0, kappa (V, K), in extraction order (not sorted).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn as nn

from lobes_v14 import LobeSH, WatsonZonal
from model_v11 import fibonacci_sphere, sh_basis

ORDER = 8


def _exps() -> np.ndarray:
    return np.array([e for e in itertools.product(range(ORDER + 1), repeat=3) if sum(e) == ORDER])


class Decomposer(nn.Module):
    def __init__(self, K: int = 3, n_it: int = 10, n_ref: int = 1, kmin: float = 1.0, kmax: float = 200.0,
                 n_grid: int = 1000, max_step: float = 0.25):
        super().__init__()
        self.K, self.n_it, self.n_ref, self.max_step = K, n_it, n_ref, max_step
        E = _exps()                                                       # (45, 3)
        rng = np.random.default_rng(0)
        X = rng.normal(size=(4000, 3))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        B, _ = sh_basis(X, ORDER)                                         # (n, 45) v11 basis
        Mon = np.prod(X[:, None, :] ** E[None], -1)                       # (n, 45)
        T = np.linalg.lstsq(Mon, B, rcond=None)[0]                        # monomial coefs = T @ sh coefs
        assert np.abs(Mon @ T - B).max() < 1e-6, "monomial map not exact (sh_basis is float32)"
        self.register_buffer("T", torch.tensor(T, dtype=torch.float32))
        # derivative tables: type 0 value, 1-3 d/dx_i, 4-9 d2/dx_i dx_j (i <= j)
        types = [()] + [(i,) for i in range(3)] + [(i, j) for i in range(3) for j in range(i, 3)]
        ex, co = [], []
        for t in types:
            e = E.copy()
            c = np.ones(len(E))
            for i in t:
                c = c * e[:, i]
                e[:, i] = np.maximum(e[:, i] - 1, 0)
            ex.append(e)
            co.append(c)
        self.register_buffer("ex", torch.tensor(np.stack(ex), dtype=torch.long))       # (10, 45, 3)
        self.register_buffer("co", torch.tensor(np.stack(co), dtype=torch.float32))    # (10, 45)
        g = fibonacci_sphere(2 * n_grid)
        g = g[g[:, 2] >= 0]
        self.register_buffer("grid", torch.tensor(g, dtype=torch.float32))
        self.register_buffer("Bg", torch.tensor(sh_basis(g, ORDER)[0], dtype=torch.float32))
        self.watson = WatsonZonal(ORDER)
        self.lobe_sh = LobeSH(ORDER, 150)
        l = torch.arange(0, ORDER + 1, 2, dtype=torch.float32)
        self.register_buffer("a_l", (2 * l + 1) / (4 * math.pi))
        self.register_buffer("lc", l * (l + 1) / 2)
        kg = torch.exp(torch.linspace(math.log(kmin), math.log(kmax), 512))
        with torch.no_grad():
            c = self.watson(kg)
            h1 = (c * self.a_l).sum(-1)
            kn = (c * self.a_l * self.lc).sum(-1) / h1
        assert bool((kn[1:] > kn[:-1]).all()), "curvature lookup not monotone"
        self.register_buffer("kg", kg)
        self.register_buffer("kn", kn)
        # host copies of constants used inside peak/kappa_of: no device->host sync or host->device copy per call
        # (same values as float(kn[0]) / torch.tensor([1, 0, 0]); required for CUDA graph capture)
        self.kn_lo, self.kn_hi = float(kn[0]), float(kn[-1])
        self.register_buffer("ax1", torch.tensor([1.0, 0, 0]))
        self.register_buffer("ax2", torch.tensor([0, 1.0, 0]))
        self.register_buffer("eye2", torch.eye(2))
        self.register_buffer("eye3", torch.eye(3))
        self.register_buffer("hidx", torch.tensor([[4, 5, 6], [5, 7, 8], [6, 8, 9]]))

    def poly(self, m: torch.Tensor, x: torch.Tensor):
        """m (V, 45) monomial coefs, x (V, 3) -> value (V,), grad (V, 3), Hessian (V, 3, 3)."""
        pw = torch.stack([torch.ones_like(x)] + [x ** k for k in range(1, ORDER + 1)], -1)   # (V, 3, 9)
        mono = (pw[:, 0][:, self.ex[..., 0]] * pw[:, 1][:, self.ex[..., 1]] * pw[:, 2][:, self.ex[..., 2]])  # (V, 10, 45)
        out = (mono * self.co * m[:, None, :]).sum(-1)                                     # (V, 10)
        H = out[:, self.hidx]                                                               # (V, 3, 3)
        return out[:, 0], out[:, 1:4], H

    def kappa_of(self, kn_meas: torch.Tensor) -> torch.Tensor:
        """Invert the normalised peak curvature -> kappa (piecewise linear in log kappa, clamped to the table)."""
        q = kn_meas.clamp(self.kn_lo, self.kn_hi)
        i = torch.searchsorted(self.kn, q.detach().contiguous()).clamp(1, len(self.kn) - 1)
        k0, k1 = self.kn[i - 1], self.kn[i]
        t = (q - k0) / (k1 - k0)
        return torch.exp(torch.log(self.kg[i - 1]) * (1 - t) + torch.log(self.kg[i]) * t)

    def peak(self, r: torch.Tensor, x: torch.Tensor):
        """Safeguarded Riemannian Newton ascent of residual SH r (V, 45) from x (V, 3). Returns x, value, tangent Hess trace."""
        m = r @ self.T.T
        for _ in range(self.n_it):
            v, g, H = self.poly(m, x)
            a = torch.where(x[:, :1].abs() < 0.9, self.ax1, self.ax2)
            t1 = torch.nn.functional.normalize(torch.cross(x, a, dim=-1), dim=-1)
            t2 = torch.cross(x, t1, dim=-1)
            tb = torch.stack([t1, t2], 1)                                                    # (V, 2, 3)
            gh = torch.einsum("vkd,vd->vk", tb, g)
            Hh = torch.einsum("vkd,vde,vje->vkj", tb, H, tb) - (8 * v)[:, None, None] * self.eye2
            p, q, s = Hh[:, 0, 0], Hh[:, 1, 1], Hh[:, 0, 1]
            lmax = (p + q) / 2 + torch.sqrt(((p - q) / 2) ** 2 + s ** 2 + 1e-12)
            mu = torch.relu(lmax + 0.05 * ((p + q).abs() / 2 + 1e-4))                       # make Hh - mu I neg. definite
            a11, a22 = p - mu, q - mu
            det = a11 * a22 - s ** 2
            xi = -torch.stack([a22 * gh[:, 0] - s * gh[:, 1], -s * gh[:, 0] + a11 * gh[:, 1]], -1) / det[:, None]
            nrm = xi.norm(dim=-1, keepdim=True)
            xi = xi * torch.clamp(self.max_step / (nrm + 1e-12), max=1.0)
            x = torch.nn.functional.normalize(x + torch.einsum("vk,vkd->vd", xi, tb), dim=-1)
        v, g, H = self.poly(m, x)
        P = self.eye3 - x[:, :, None] * x[:, None, :]
        tr = torch.einsum("vij,vji->v", P, H) - 2 * 8 * v                                  # trace of the tangent Hessian
        return x, v, tr

    def lobe(self, x, v, tr):
        """Band-limited Watson lobe at x matching value v and tangent curvature tr -> (w, kappa, sh (V, 45))."""
        A = torch.relu(v)
        kap = self.kappa_of(-tr / (2 * v.clamp_min(1e-6)))
        c = self.watson(kap)                                                                 # (V, 5) Legendre moments
        h1 = (c * self.a_l).sum(-1)
        w = A / h1
        sh = self.lobe_sh(x[:, None, :], (w[:, None] * c)[:, None, :])[:, 0]
        return w, kap, sh

    def forward(self, f: torch.Tensor) -> dict:
        V = f.shape[0]
        res = f
        X, Wt, Kp, SH = [], [], [], []
        for _ in range(self.K):
            with torch.no_grad():
                x0 = self.grid[(res @ self.Bg.T).argmax(-1)]
            x, v, tr = self.peak(res, x0)
            w, kap, sh = self.lobe(x, v, tr)
            X.append(x); Wt.append(w); Kp.append(kap); SH.append(sh)
            res = res - sh
        for _ in range(self.n_ref):
            for i in range(self.K):
                others = sum(SH[j] for j in range(self.K) if j != i)
                x, v, tr = self.peak(f - others, X[i])
                Wt[i], Kp[i], SH[i] = self.lobe(x, v, tr)
                X[i] = x
        return {"u": torch.stack(X, 1), "w": torch.stack(Wt, 1), "kappa": torch.stack(Kp, 1),
                "res": f - sum(SH)}


def frac(w: torch.Tensor):
    """(V, K) fractions with a detached denominator and the detached non-dominant mask (as lobe_prior nd_frac)."""
    f = w / w.sum(-1, keepdim=True).detach().clamp_min(1e-6)
    nd = torch.ones_like(f)
    nd.scatter_(1, w.detach().argmax(-1, keepdim=True), 0.0)
    return f, nd


def ard_term(d: dict, eps: float = 0.05) -> torch.Tensor:
    f, nd = frac(d["w"])
    return (nd * torch.log1p(f / eps)).sum(-1).mean()


def sep_term(d: dict, deg: float = 35.0) -> torch.Tensor:
    """Smaller lobe's fraction x closeness s = (|u_i.u_j| - cos SEP) / (1 - cos SEP) for pairs within SEP (directions detached)."""
    c0 = math.cos(math.radians(deg))
    f, _ = frac(d["w"])
    u, w = d["u"].detach(), d["w"].detach()
    s = torch.triu(((torch.einsum("vid,vjd->vij", u, u).abs() - c0) / (1 - c0)).clamp_min(0), diagonal=1)
    small = torch.where(w[:, :, None] <= w[:, None, :], f[:, :, None], f[:, None, :])
    return (s * small).sum((1, 2)).mean()
