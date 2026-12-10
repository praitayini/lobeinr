"""Zonal building blocks for Needlet v14: Legendre recursion, Watson zonal coefficients, lobe -> SH (addition theorem),
and the needlet layer of the technical note (sec. 4, appendix A).

SH convention: the v11 basis (model_v11.sh_basis = DIPY descoteaux07, legacy=False, real, orthonormal, even l <= 8,
gradient-table frame). For a unit-mass zonal lobe W(u . v) with Legendre moments c_l = int W P_l / int W (c_0 = 1), the
addition theorem sum_m Y_lm(u) Y_lm(v) = (2l + 1) / (4 pi) P_l(u . v) gives the SH coefficients f_lm = c_l Y_lm(u), and
the lobe integrates to 1 over the sphere, so a weight w is the lobe's WM signal fraction (as the v11 fODF integral).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v11 import fibonacci_sphere, sh_basis


def legendre_even(t: torch.Tensor, order: int) -> torch.Tensor:
    """(..., order / 2 + 1) P_l(t) for l = 0, 2, ..., order (Bonnet recursion)."""
    p_prev, p_cur = torch.ones_like(t), t
    out = [p_prev]
    for l in range(1, order):
        p_prev, p_cur = p_cur, ((2 * l + 1) * t * p_cur - l * p_prev) / (l + 1)
        if (l + 1) % 2 == 0:
            out.append(p_cur)
    return torch.stack(out, -1)


class WatsonZonal(nn.Module):
    """c_l(kappa) for the Watson density W(t) ~ exp(kappa t^2), by Gauss-Legendre quadrature in theta on [0, pi/2]
    (t = cos theta; even integrands), exact to float precision for kappa <= ~500 and differentiable in kappa."""

    def __init__(self, order: int = 8, n_quad: int = 256):
        super().__init__()
        x, w = np.polynomial.legendre.leggauss(n_quad)
        th = (x + 1) * math.pi / 4
        wt = w * math.pi / 4 * np.sin(th)
        t = np.cos(th)
        self.register_buffer("logw", torch.tensor(np.log(wt), dtype=torch.float32))
        self.register_buffer("s2", torch.tensor(t ** 2 - 1, dtype=torch.float32))
        self.register_buffer("P", legendre_even(torch.tensor(t, dtype=torch.float64), order).float())

    def forward(self, kappa: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(self.logw + kappa[..., None] * self.s2, -1)
        return p @ self.P


class LobeSH(nn.Module):
    """Sum of weighted zonal lobes -> SH coefficients in the v11 basis.

    Exact projection: sum_k a_k sum_l c_kl (2l+1)/(4 pi) P_l(u_k . d_j) lies in the span of the even l <= order basis, so
    least squares on a fixed well-conditioned direction set d_j recovers f_lm = sum_k a_k c_kl Y_lm(u_k) to float
    precision with the basis normalisation of sh_basis, whatever its convention.
    """

    def __init__(self, order: int = 8, n_dirs: int = 150):
        super().__init__()
        self.order = order
        d = fibonacci_sphere(2 * n_dirs)
        d = d[d[:, 2] >= 0]
        B, _ = sh_basis(d, order)
        self.register_buffer("D", torch.tensor(d, dtype=torch.float32))
        self.register_buffer("Bpinv", torch.tensor(np.linalg.pinv(B.astype(np.float64)), dtype=torch.float32))
        self.register_buffer("deg_scale", torch.tensor([(2 * l + 1) / (4 * math.pi) for l in range(0, order + 1, 2)],
                                                       dtype=torch.float32))
        self.cond = float(np.linalg.cond(B))

    def zonal_on_dirs(self, u: torch.Tensor, ac: torch.Tensor) -> torch.Tensor:
        """u (..., K, 3) unit, ac (..., K, n_deg) weighted moments -> (..., K, N) truncated lobe values on D."""
        t = (u @ self.D.T).clamp(-1, 1)
        return (legendre_even(t, self.order) * (ac * self.deg_scale)[..., None, :]).sum(-1)

    def forward(self, u: torch.Tensor, ac: torch.Tensor) -> torch.Tensor:
        """(..., K, n_coef) per-lobe SH coefficients."""
        return self.zonal_on_dirs(u, ac) @ self.Bpinv.T


class NeedletLayer(nn.Module):
    """Zonal nonlinearity sigma(t) = sum_l a_l P_l(t), t = <u_k, v_k>, v_k = normalize(W_k h + b_k) (note sec. 4.1-4.2,
    appendix A). a_l = softplus(alpha_l) exp(-(l / B)^2) with a per-unit learnable log-scale log B (positive-definite by
    Schoenberg). Odd and even degrees up to L. init: 'note' = appendix A (alpha 0, B 4, u ~ N(0, I)); 'siren' scales the
    to_vec weights by w0 / fan_in like SIREN's first layer, so t is spread over [-1, 1] at init; out_norm divides by the
    window sum at t = 1 so activations stay O(1) whatever L and B."""

    def __init__(self, in_features: int, out_features: int, L: int = 4, scale0: float = 4.0,
                 trainable_scale: bool = True, init: str = "note", w0: float = 1.0, out_norm: bool = True):
        super().__init__()
        self.L, self.out_features, self.out_norm = L, out_features, out_norm
        self.to_vec = nn.Linear(in_features, 3 * out_features)
        self.dirs = nn.Parameter(torch.randn(out_features, 3))
        self.log_scale = nn.Parameter(torch.full((out_features,), math.log(scale0)), requires_grad=trainable_scale)
        self.alpha = nn.Parameter(torch.zeros(out_features, L + 1))
        if init == "siren":
            with torch.no_grad():
                b = w0 * math.sqrt(6 / in_features)
                self.to_vec.weight.uniform_(-b, b)
                self.to_vec.bias.uniform_(-b, b)

    def coefficients(self) -> torch.Tensor:
        l = torch.arange(self.L + 1, dtype=self.alpha.dtype, device=self.alpha.device)
        window = torch.exp(-(l[None, :] / self.log_scale.exp()[:, None]) ** 2)
        a = F.softplus(self.alpha) * window
        return a / a.sum(-1, keepdim=True) if self.out_norm else a

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        v = F.normalize(self.to_vec(h).view(*h.shape[:-1], self.out_features, 3), dim=-1)
        u = F.normalize(self.dirs, dim=-1)
        t = (v * u).sum(-1).clamp(-1.0, 1.0)
        a = self.coefficients()
        p_prev, p_cur = torch.ones_like(t), t
        out = a[:, 0] * p_prev + a[:, 1] * p_cur
        for l in range(1, self.L):
            p_prev, p_cur = p_cur, ((2 * l + 1) * t * p_cur - l * p_prev) / (l + 1)
            out = out + a[:, l + 1] * p_cur
        return out
