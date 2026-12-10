"""Differentiable MSMT-CSD refit = the score_v14 refit (dwi2fod msmt_csd: WM lmax 8 + GM + CSF, resp_bt dhollander
responses, hard non-negativity of the WM fODF on MRtrix's built-in 300 directions and of GM/CSF, plain LS over the
b0 + diffusion rows), in the model units and basis (v11 descoteaux07 SH, bvec frame; WM kernel = 1 at b=0, so
sqrt(4 pi) f_00 = WM signal fraction). MRtrix units = model units x sqrt(4 pi) x max(mean b0, 50) / WM response b0.

Per voxel: min_c ||H c - y||^2 s.t. C c >= 0. With H = Q R and x = R c this is least-distance programming,
min ||x - Q^T y||^2 s.t. E x >= 0 (E = C R^-1), solved exactly by Lawson-Hanson NNLS (scipy, CPU worker pool; no gradient).
Given its active set W, the solution is the projection x = (I - E_W^T (E_W E_W^T)^-1 E_W) Q^T y, c = R^-1 x, which is
differentiable in y (exact gradient for a locally constant active set).
"""
from __future__ import annotations

import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import nnls

_E = None


def _init(E):
    global _E
    _E = E


def _active(b_chunk: np.ndarray) -> list[np.ndarray]:
    out = []
    E = _E
    for b in b_chunk:
        f = -E @ b
        A = np.vstack([E.T, f[None]])
        rhs = np.zeros(A.shape[0])
        rhs[-1] = 1.0
        u, rn = nnls(A, rhs, maxiter=10000)
        out.append(np.flatnonzero(u > 0) if rn > 1e-12 else np.zeros(0, int))
    return out


def read_resp(p) -> np.ndarray:
    rows = [r for r in open(p).read().splitlines() if r.strip() and not r.startswith("#")]
    return np.array([[float(x) for x in r.split()] for r in rows])


class DiffRefit(nn.Module):
    def __init__(self, sh_basis_fn, dirs: list[np.ndarray], R: np.ndarray, gm: np.ndarray, csf: np.ndarray, n_b0: int,
                 nn_dirs: np.ndarray, workers: int = 8):
        """dirs: per shell (n_s, 3) unit vectors (bvec frame); R (S, 5) model WM kernel R_l(s); gm/csf (S,) attenuation
        of the isotropic responses relative to b0; n_b0 = number of b0 rows (first rows of y); nn_dirs (D, 3) constraint
        directions in the bvec frame."""
        super().__init__()
        nc = 47
        b0row = np.zeros(nc)
        b0row[0] = math.sqrt(4 * math.pi)
        b0row[45:] = 1.0
        rows = [np.tile(b0row, (n_b0, 1))]
        _, lv = sh_basis_fn(np.array([[0, 0, 1.0]]), 8)
        for s, d in enumerate(dirs):
            blk = np.zeros((len(d), nc))
            blk[:, :45] = sh_basis_fn(d, 8)[0].astype(np.float64) * R[s][lv // 2]
            blk[:, 45], blk[:, 46] = gm[s], csf[s]
            rows.append(blk)
        H = np.vstack(rows)
        Bn = sh_basis_fn(nn_dirs, 8)[0].astype(np.float64)
        C = np.zeros((len(Bn) + 2, nc))
        C[:len(Bn), :45] = Bn
        C[len(Bn), 45] = C[len(Bn) + 1, 46] = 1.0
        Q, Rm = np.linalg.qr(H)
        Ri = np.linalg.inv(Rm)
        self.E_np = C @ Ri
        self.nc, self.n_b0, self.workers = nc, n_b0, workers
        self.pool = None
        for k, v in (("H", H), ("C", C), ("Q", Q), ("Ri", Ri), ("E", self.E_np)):
            self.register_buffer(k, torch.tensor(v, dtype=torch.float64))

    def active_sets(self, b: np.ndarray) -> list[np.ndarray]:
        if self.workers <= 1:
            _init(self.E_np)
            return _active(b)
        if self.pool is None:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                            initargs=(self.E_np,))
        chunks = np.array_split(b, self.workers * 2)
        return [w for part in self.pool.map(_active, chunks) for w in part]

    def forward(self, y: torch.Tensor, return_info: bool = False):
        """y (V, n_rows) attenuation rows in H order -> c (V, 47) float64 (WM SH 45, gm, csf fractions)."""
        b = y.to(self.Q.dtype) @ self.Q                                   # Q^T y per voxel
        W = self.active_sets(b.detach().cpu().numpy())
        V = len(W)
        k = max(1, max(len(w) for w in W))
        idx = np.zeros((V, k), np.int64)
        msk = np.zeros((V, k))
        for i, w in enumerate(W):
            idx[i, :len(w)] = w
            msk[i, :len(w)] = 1.0
        idx = torch.from_numpy(idx).to(b.device)
        msk = torch.from_numpy(msk).to(b.device)
        Ew = self.E[idx] * msk[..., None]                                 # (V, k, nc), padded rows zero
        M = Ew @ Ew.transpose(1, 2) + torch.diag_embed(1.0 - msk)         # padded diagonal -> identity
        lam = torch.linalg.solve(M, Ew @ b[..., None])                    # (V, k, 1)
        x = b - (Ew.transpose(1, 2) @ lam)[..., 0]
        c = x @ self.Ri.T
        if return_info:
            Cc = c.detach() @ self.C.T
            sc = c.detach()[:, :45].norm(dim=1, keepdim=True).clamp_min(1e-12)
            return c, {"n_active_mean": float(msk.sum(1).mean()), "n_active_max": int(k),
                       "min_constraint_rel": float((Cc / sc).min())}
        return c
