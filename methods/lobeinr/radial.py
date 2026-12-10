"""RADIAL=mlp: one global, b-continuous white-matter kernel R_l(b) in place of the per-shell response table.

    R_0(b) = R00 * exp(-Phi(t)),                                   t = b / 1000 s/mm^2
    R_l(b) = R_0(b) * s_l * tanh(t^(l/2) * softplus(m_l(t))),       l = 2, 4, ...,   s_l = (-1)^(l/2)

Phi(t) = a_0 t + sum_j a_j [tanh(u_j t + c_j) - tanh(c_j)] with a_j, u_j > 0 (softplus of free parameters), and m is a
small tanh MLP of t. By construction, for every b >= 0: R_0 > 0 and non-increasing, R_0(0) = R00, R_l(0) = 0 for l > 0,
|R_l| < R_0, the sign alternates with the degree (as in a prolate single-fibre response), R_l / R_0 = O(b^(l/2)) as
b -> 0 (true for any kernel), and every R_l is smooth in b. Everything is computed in float64.

RadialKernel.fit_table pre-fits it to the per-shell table: exact at the shells (a last-layer polish), and close to a
stick + zeppelin fit of the table (corrected to pass through the table) between and beyond the shells.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B_REF = 1000.0
DT = torch.float64
_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


def softplus_inv(y: torch.Tensor) -> torch.Tensor:
    y = torch.as_tensor(y, dtype=DT)
    return torch.where(y > 20, y, torch.log(torch.expm1(y.clamp_max(20))))


def _legendre(n_deg: int) -> np.ndarray:
    return np.stack([np.polynomial.legendre.Legendre.basis(2 * k)(_GL_X) for k in range(n_deg)])


def sz_kernel(params: np.ndarray, t: np.ndarray, n_deg: int) -> np.ndarray:
    """Stick + zeppelin zonal kernel (N, n_deg), R_0(0) = 4 pi. params: f_stick, D_a, D_par, D_perp / D_par
    (diffusivities in um^2/ms, so the exponent is t D)."""
    f, da, dpar, kap = (float(v) for v in params)
    c2 = _GL_X ** 2
    t = np.asarray(t, np.float64)[:, None]
    K = f * np.exp(-t * da * c2) + (1 - f) * np.exp(-t * dpar * (kap + (1 - kap) * c2))
    return 2 * np.pi * (K * _GL_W) @ _legendre(n_deg).T


def fit_sz(t_s: np.ndarray, table: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares stick + zeppelin fit of a (S, n_deg) table normalised to R_0(0) = 4 pi; residuals in units of
    each shell's R_0. Returns the parameters and the rms residual."""
    from scipy.optimize import least_squares

    def res(p):
        return ((sz_kernel(p, t_s, table.shape[1]) - table) / table[:, :1]).ravel()

    best = None
    for f in (0.3, 0.5, 0.7):
        for da in (1.5, 2.5):
            r = least_squares(res, [f, da, 1.5, 0.3], bounds=([0, 0, 0, 0], [1, 5, 5, 1]))
            if best is None or r.cost < best.cost:
                best = r
    return best.x, float(np.sqrt(np.mean(best.fun ** 2)))


class RadialKernel(nn.Module):
    def __init__(self, b_shells, table, r00: float = 4 * math.pi, h_phi: int = 16, h_ratio: int = 32, seed: int = 0):
        """b_shells (S,) in s/mm^2 and table (S, n_deg): the per-shell kernel this function is fitted to (fit_table)
        and measured against (log_dev, cap). Parameters come from a private generator: the global RNG is untouched."""
        super().__init__()
        table = np.asarray(table, np.float64)
        n_deg = table.shape[1]
        self.n_deg, self.h_phi, self.h_ratio, self.seed = n_deg, h_phi, h_ratio, seed
        g = torch.Generator().manual_seed(seed)

        def rn(*s):
            return torch.randn(*s, generator=g, dtype=DT)

        self.register_buffer("r00", torch.tensor(float(r00), dtype=DT))
        self.register_buffer("sign", torch.tensor([(-1.0) ** k for k in range(1, n_deg)], dtype=DT))
        self.register_buffer("half_l", torch.arange(1, n_deg, dtype=DT))
        self.register_buffer("b_shells", torch.as_tensor(np.asarray(b_shells, np.float64)))
        self.register_buffer("table", torch.as_tensor(table))
        self.phi_lin = nn.Parameter(torch.tensor(-2.0, dtype=DT))
        self.phi_u = nn.Parameter(softplus_inv(torch.logspace(-1, 0.7, h_phi, dtype=DT)))
        self.phi_c = nn.Parameter(0.5 * rn(h_phi))
        self.phi_v = nn.Parameter(torch.full((h_phi,), -3.0, dtype=DT))
        self.w1 = nn.Parameter(rn(h_ratio, 1))
        self.b1 = nn.Parameter(0.5 * rn(h_ratio))
        self.w2 = nn.Parameter(rn(h_ratio, h_ratio) / math.sqrt(h_ratio))
        self.b2 = nn.Parameter(torch.zeros(h_ratio, dtype=DT))
        self.w3 = nn.Parameter(0.1 * rn(n_deg - 1, h_ratio) / math.sqrt(h_ratio))
        self.b3 = nn.Parameter(torch.zeros(n_deg - 1, dtype=DT))
        self.fit_info: dict = {}

    # ---- the function -------------------------------------------------------------------------------------------
    def phi_feats(self, t: torch.Tensor) -> torch.Tensor:
        u = F.softplus(self.phi_u)
        return torch.cat([t[:, None], torch.tanh(t[:, None] * u + self.phi_c) - torch.tanh(self.phi_c)], 1)

    def phi_w(self) -> torch.Tensor:
        return F.softplus(torch.cat([self.phi_lin[None], self.phi_v]))

    def phi(self, t: torch.Tensor) -> torch.Tensor:
        return self.phi_feats(t) @ self.phi_w()

    def hidden(self, t: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(t[:, None] @ self.w1.T + self.b1)
        return torch.tanh(h @ self.w2.T + self.b2)

    def m(self, t: torch.Tensor) -> torch.Tensor:
        return self.hidden(t) @ self.w3.T + self.b3

    def forward(self, b: torch.Tensor) -> torch.Tensor:
        """b (N,) in s/mm^2 -> R (N, n_deg), float64."""
        t = b.to(device=self.r00.device, dtype=DT).clamp_min(0) / B_REF
        r0 = self.r00 * torch.exp(-self.phi(t))
        ratio = self.sign * torch.tanh(t[:, None] ** self.half_l * F.softplus(self.m(t)))
        return torch.cat([r0[:, None], r0[:, None] * ratio], 1)

    # ---- targets in the parameterisation's own coordinates ------------------------------------------------------
    def _coords(self, t: torch.Tensor, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(Phi, m) that reproduce kernel rows R (N, n_deg) at t (N,), t > 0."""
        phi = -torch.log(R[:, 0] / self.r00)
        ratio = R[:, 1:] / R[:, :1]
        z = torch.atanh((ratio * self.sign).clamp(1e-300, 1 - 1e-15))
        return phi, softplus_inv(z / t[:, None] ** self.half_l)

    def check_table(self) -> None:
        T, b = self.table, self.b_shells
        assert T.shape == (b.numel(), self.n_deg) and self.n_deg >= 2, f"table {tuple(T.shape)} vs shells {b.numel()}"
        assert bool((b > 0).all()) and bool((b[1:] > b[:-1]).all()), f"shells must be positive and increasing: {b}"
        r0 = T[:, 0]
        assert bool((r0 > 0).all()) and bool((r0 < self.r00).all()), f"R_0 must lie in (0, R00): {r0}"
        assert bool((r0[1:] <= r0[:-1]).all()), f"R_0 increases with b in the table: {r0}"
        ratio = T[:, 1:] / T[:, :1]
        assert bool((ratio.abs() < 1).all()), f"|R_l| >= R_0 in the table: {ratio}"
        bad = (ratio * self.sign <= 0)
        assert not bool(bad.any()), (f"table sign pattern differs from (-1)^(l/2) at (shell, degree) "
                                     f"{bad.nonzero().tolist()}: {T.tolist()}")

    # ---- pre-fit ------------------------------------------------------------------------------------------------
    def fit_table(self, prior: str = "sz", b_max_grid: float = 5000.0, n_adam: int = 3000, n_lbfgs: int = 200,
                  w_shell: float = 10.0) -> dict:
        """Fit the function to the table (exact at the shells) with a smooth prior elsewhere. Runs on the module's
        device in float64; returns (and keeps in self.fit_info) the residuals."""
        self.check_table()
        dev = self.r00.device
        t_s = self.b_shells / B_REF
        phi_T, m_T = self._coords(t_s, self.table)
        t_g = torch.linspace(0.02, b_max_grid / B_REF, 125, dtype=DT, device=dev)
        info: dict = {"prior": prior}
        if prior == "sz":
            p, rms = fit_sz(t_s.cpu().numpy(), self.table.cpu().numpy())
            info["sz_params"] = {"f_stick": p[0], "D_a": p[1], "D_par": p[2], "D_perp": p[2] * p[3]}
            info["sz_rms_rel_R0"] = rms
            sz_s = torch.as_tensor(sz_kernel(p, t_s.cpu().numpy(), self.n_deg), device=dev)
            sz_g = torch.as_tensor(sz_kernel(p, t_g.cpu().numpy(), self.n_deg), device=dev)
            ok = bool((sz_g[:, 1:] / sz_g[:, :1] * self.sign > 0).all() and (sz_s[:, 1:] / sz_s[:, :1] * self.sign > 0).all())
            info["sz_sign_ok"] = ok
        if prior == "sz" and ok:
            phi_sz_s, m_sz_s = self._coords(t_s, sz_s)
            phi_sz_g, m_sz_g = self._coords(t_g, sz_g)
            # prior = stick + zeppelin corrected to pass through the table: Phi by an interpolated ratio, m by an
            # interpolated offset (both piecewise linear in t, constant beyond the outer shells).
            tg, ts = t_g.cpu().numpy(), t_s.cpu().numpy()
            fphi = np.interp(tg, ts, (phi_T / phi_sz_s).cpu().numpy())
            phi_P = phi_sz_g * torch.as_tensor(fphi, device=dev)
            dm = (m_T - m_sz_s).cpu().numpy()
            m_P = m_sz_g + torch.as_tensor(np.stack([np.interp(tg, ts, dm[:, k]) for k in range(dm.shape[1])], 1), device=dev)
        else:
            # no usable prior: interpolate the table's own coordinates (constant beyond the outer shells)
            tg, ts = t_g.cpu().numpy(), np.concatenate([[0.0], t_s.cpu().numpy()])
            phi_P = torch.as_tensor(np.interp(tg, ts, np.concatenate([[0.0], phi_T.cpu().numpy()])), device=dev)
            mt = m_T.cpu().numpy()
            m_P = torch.as_tensor(np.stack([np.interp(tg, ts[1:], mt[:, k]) for k in range(mt.shape[1])], 1), device=dev)
        with torch.no_grad():
            self.b3.copy_(m_P.mean(0))
            self.phi_lin.copy_(softplus_inv(torch.as_tensor(max(float(phi_T[0] / t_s[0]), 1e-3))))

        def loss_fn():
            ls = (self.phi(t_s) - phi_T).pow(2).mean() + (self.m(t_s) - m_T).pow(2).mean()
            lg = (self.phi(t_g) - phi_P).pow(2).mean() + (self.m(t_g) - m_P).pow(2).mean()
            return w_shell * ls + lg

        with torch.enable_grad():
            opt = torch.optim.Adam(self.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_adam, eta_min=1e-4)
            for _ in range(n_adam):
                opt.zero_grad()
                loss = loss_fn()
                loss.backward()
                opt.step()
                sch.step()
            lb = torch.optim.LBFGS(self.parameters(), lr=1.0, max_iter=n_lbfgs, tolerance_grad=1e-14,
                                   tolerance_change=1e-16, history_size=50, line_search_fn="strong_wolfe")

            def closure():
                lb.zero_grad()
                v = loss_fn()
                v.backward()
                return v
            lb.step(closure)
        with torch.no_grad():
            info["prefit_loss"] = float(loss_fn())
            info["prior_rms_phi"] = float((self.phi(t_g) - phi_P).pow(2).mean().sqrt())
            info["prior_rms_m"] = float((self.m(t_g) - m_P).pow(2).mean().sqrt())
        self._polish(t_s, phi_T, m_T)
        # a stale .grad from the pre-fit would enter the trainer's clip_grad_norm_ even with requires_grad False
        self.zero_grad(set_to_none=True)
        R = self(self.b_shells).detach()
        rel = ((R - self.table) / self.table).abs()
        info["max_rel_err_shells"] = float(rel.max())
        info["rel_err_shells"] = rel.cpu().tolist()
        info["float32_equal"] = int((R.float() == self.table.float()).sum())
        info["float32_total"] = int(R.numel())
        self.fit_info = info
        return info

    @torch.no_grad()
    def _polish(self, t_s: torch.Tensor, phi_T: torch.Tensor, m_T: torch.Tensor, passes: int = 3) -> None:
        """Exact interpolation at the shells by a minimum-norm change of the last linear layers. Phi's positive weights
        change by a relative (a_j-scaled) minimum-norm step and must stay positive."""
        for _ in range(passes):
            Fp = self.phi_feats(t_s)
            a = self.phi_w()
            D2 = a ** 2
            lam = torch.linalg.solve((Fp * D2) @ Fp.T, phi_T - Fp @ a)
            a_new = a + D2 * (Fp.T @ lam)
            assert bool((a_new > 0).all()), "polish would make a Phi weight non-positive"
            self.phi_lin.copy_(softplus_inv(a_new[0]))
            self.phi_v.copy_(softplus_inv(a_new[1:]))
            G = torch.cat([self.hidden(t_s), torch.ones_like(t_s)[:, None]], 1)
            dW = (G.T @ torch.linalg.solve(G @ G.T, m_T - self.m(t_s))).T
            self.w3.add_(dW[:, :-1])
            self.b3.add_(dW[:, -1])

    # ---- training-time helpers ----------------------------------------------------------------------------------
    @torch.no_grad()
    def log_dev(self) -> torch.Tensor:
        """(S, n_deg) log(R / table) at the shells (same sign by construction)."""
        return torch.log(self(self.b_shells) / self.table)

    @torch.no_grad()
    def project_cap(self, cap: float, ref: list[torch.Tensor], iters: int = 30) -> float:
        """Hard cap max |log(R / table)| <= cap at the shells: if violated, move the parameters back along the straight
        line to `ref` (the pre-fit parameters, deviation 0) to the largest fraction that satisfies it (bisection).
        The function stays one constrained function of b. Returns the fraction kept (1.0 = no change)."""
        if float(self.log_dev().abs().max()) <= cap:
            return 1.0
        params = list(self.parameters())
        cur = [p.detach().clone() for p in params]
        lo, hi = 0.0, 1.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            for p, c, r in zip(params, cur, ref):
                p.copy_(r + mid * (c - r))
            if float(self.log_dev().abs().max()) <= cap:
                lo = mid
            else:
                hi = mid
        for p, c, r in zip(params, cur, ref):
            p.copy_(r + lo * (c - r))
        return lo

    def meta(self) -> dict:
        return {"b_ref": B_REF, "n_deg": self.n_deg, "h_phi": self.h_phi, "h_ratio": self.h_ratio, "seed": self.seed,
                "r00": float(self.r00), "b_shells": self.b_shells.cpu().tolist(), "table": self.table.cpu().tolist(),
                "fit": self.fit_info}

    @classmethod
    def from_saved(cls, d: dict) -> "RadialKernel":
        """Rebuild from a checkpoint's "radial" entry ({"state", "meta"})."""
        mt = d["meta"]
        rk = cls(mt["b_shells"], mt["table"], mt["r00"], mt["h_phi"], mt["h_ratio"], mt["seed"])
        rk.load_state_dict(d["state"])
        rk.fit_info = mt.get("fit", {})
        return rk


def attach_radial(model: nn.Module, b_shells, table, learn: bool, h_phi: int = 16, h_ratio: int = 32,
                  seed: int = 0, device: str = "cpu") -> dict:
    """Put a pre-fitted RadialKernel on `model` (a NeuralFODF with learn_r = 0) as model.radial and route model.R()
    through it. Built and pre-fitted on the CPU under a forked RNG, so the trainer's random streams are unchanged."""
    import types
    assert not model.R_log.requires_grad, "RADIAL replaces LEARN_R; use LEARN_R=0"
    with torch.random.fork_rng(devices=[]):
        rk = RadialKernel(b_shells, table, 4 * math.pi, h_phi, h_ratio, seed)
        info = rk.fit_table()
    rk.requires_grad_(bool(learn))
    model.radial = rk.to(model.R_init.device if device == "model" else "cpu")

    cache: dict = {}

    def R(self) -> torch.Tensor:
        # one evaluation per parameter state: the trainer calls R() once per shell; optimizer steps and the cap
        # projection update the parameters in place, which bumps their _version and invalidates the entry.
        key = (torch.is_grad_enabled(), tuple(p._version for p in self.radial.parameters()))
        if cache.get("key") != key:
            cache["key"] = key
            cache["R"] = self.radial(self.radial.b_shells).to(device=self.R_init.device, dtype=self.R_init.dtype)
        return cache["R"]

    model.R = types.MethodType(R, model)
    return info


def baked_state_dict(model: nn.Module) -> dict:
    """State dict loadable by the plain NeuralFODF (predict_bridge.py): radial.* dropped, R_init = the learned R at the
    training shells (float32, as used in training), R_log = 0, so model.R() returns exactly the trained kernel."""
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("radial.")}
    sd["R_init"] = model.R().detach().to(sd["R_init"].dtype).clone()
    sd["R_log"] = torch.zeros_like(sd["R_log"])
    return sd
