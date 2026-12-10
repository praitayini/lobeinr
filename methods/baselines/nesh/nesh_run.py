"""NeSH (Hendriks, Vilanova, Chamberland, CDMRI 2023, arXiv 2308.08210) reimplemented from the paper; no official code.

Paper settings (Sec. 2): voxel coordinates scaled to [-1, 1]; NeRF-style positional encoding with l_pos = 12 and
sigma = 4 (input size 75 = 3 raw + 2 x 3 x 12); MLP n_layers = 4, hidden 2048; output = real, even-order SH
coefficients of the signal (MRtrix3 basis), l_max 8, or 2 when trained on <= 10 directions; loss
(1/N) sum_i [smooth_L1(S_i - S_hat_i) + lambda sum |k_i|], lambda = 1e-5, on the raw dMRI signal; Adam (defaults),
lr 1e-4, batch 1000, 55 epochs. One network per shell (the paper fits single shells).
Unstated in the paper, taken from the authors' follow-up code (tomhend/MSMT-CSD_INR models.Fod_NeSH, whose
positional_encoding gives exactly the 75-dim input): the encoding js = 2^linspace(0, sigma, l_pos) * pi with raw coords
concatenated, ReLU activations, and n_layers counted as 1 input + (n_layers - 1) hidden Linear+ReLU + linear head.
Hidden layers are NOT weight-tied (the pre-2026-11-13 upstream list-multiplication tied them; that was a bug).
smooth_L1 is summed over the voxel's directions (the paper's per-voxel S_i is the vector of directions).

Output: OUT/predicted_full.nii.gz (raw order; every DW direction of every shell predicted; measured b0 copied; same
writer as every other baseline) for the MSMT-CSD refit readout.
Usage: nesh_run.py --data-dir STAGED --split sp6 --out PRED [--epochs 55] [--lmax auto] [--shells 1000,2000,3000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/needlet_v14"))
from common_v11 import load_subject, save_raw_prediction  # noqa: E402
from dipy.core.sphere import Sphere  # noqa: E402
from dipy.reconst.shm import sh_to_sf  # noqa: E402


def positional_encoding(x: torch.Tensor, lpos: int, sigma: float) -> torch.Tensor:
    js = 2 ** torch.linspace(0, sigma, lpos, device=x.device) * torch.pi
    jx = torch.einsum("ix,j->ijx", x, js)
    return torch.cat([x, torch.sin(jx).reshape(x.shape[0], -1), torch.cos(jx).reshape(x.shape[0], -1)], -1)


class NeSH(nn.Module):
    def __init__(self, n_out: int, lpos: int = 12, sigma: float = 4.0, hidden: int = 2048, n_layers: int = 4):
        super().__init__()
        self.lpos, self.sigma = lpos, sigma
        layers = [nn.Linear(3 + 6 * lpos, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.mlp = nn.Sequential(*layers, nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.mlp(positional_encoding(x, self.lpos, self.sigma))


def sh_basis(v: np.ndarray, lmax: int) -> np.ndarray:
    """(n_dirs, n_coef) real symmetric SH, MRtrix3 convention (DIPY tournier07, legacy=False), bvec frame."""
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    n = (lmax + 1) * (lmax + 2) // 2
    return sh_to_sf(np.eye(n), Sphere(xyz=v), sh_order_max=lmax, basis_type="tournier07", legacy=False).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", default="sp6")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shells", default="")
    ap.add_argument("--lmax", default="auto", help="auto = paper rule (2 if <= 10 train dirs else 8), or an int")
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--l1", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke: stop each shell after this many steps")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subj = load_subject(a.data_dir, split_tag=a.split)
    m = subj.mask
    idx = np.argwhere(m).astype(np.float32)
    X = torch.from_numpy(2 * idx / (np.array(m.shape, np.float32) - 1) - 1).to(dev)
    shells = [int(s) for s in a.shells.split(",")] if a.shells else subj.shells
    col = {int(v): k for k, v in enumerate(subj.diff_idx)}
    att = np.zeros((m.sum(), len(subj.diff_idx)), np.float32)
    b0s = subj.b0_safe[m]
    info = {"method": "NeSH (reimplementation)", "args": {k: str(v) for k, v in vars(a).items()}, "device": str(dev),
            "shells": {}}
    for s in shells:
        tr, va, allv = subj.shell_vols(s, subj.train_idx), subj.shell_vols(s, subj.val_idx), subj.shell_vols(s)
        lmax = (2 if len(tr) <= 10 else 8) if a.lmax == "auto" else int(a.lmax)
        B = torch.from_numpy(sh_basis(subj.bvecs[tr], lmax)).float().to(dev)
        Y = torch.from_numpy(subj.data[m][:, tr]).float().to(dev)
        torch.manual_seed(a.seed)
        net = NeSH(B.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        N = len(X)
        nb = N // a.batch
        print(f"shell {s}: {len(tr)} train dirs -> lmax {lmax} ({B.shape[1]} coef); {N} voxels, {nb} steps/epoch", flush=True)
        tf = time.time()
        step, hist = 0, []
        for ep in range(a.epochs):
            perm = torch.randperm(N, device=dev)
            tot = 0.0
            for b in range(nb):
                i = perm[b * a.batch:(b + 1) * a.batch]
                k = net(X[i])
                loss = F.smooth_l1_loss(k @ B.T, Y[i], reduction="none").sum(1).mean() + a.l1 * k.abs().sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach()) if b % 50 == 0 else 0.0
                step += 1
                if a.max_steps and step >= a.max_steps:
                    break
            hist.append(tot / max(1, (nb + 49) // 50))
            print(f"  ep {ep} loss {hist[-1]:.2f} ({time.time() - tf:.0f}s)", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        fit_s = time.time() - tf
        net.eval()
        Ba = torch.from_numpy(sh_basis(subj.bvecs[allv], lmax)).float().to(dev)
        with torch.no_grad():
            S = torch.cat([net(X[j:j + 100000]) @ Ba.T for j in range(0, N, 100000)]).cpu().numpy()
        a_s = S / b0s[:, None]
        att[:, [col[int(v)] for v in allv]] = a_s
        g = np.clip(subj.data[m][:, allv] / b0s[:, None], 0, 1)
        ps = lambda c: float(10 * np.log10(1 / np.mean((np.clip(a_s[:, c], 0, 1) - g[:, c]) ** 2)))  # noqa: E731
        al = list(allv)
        te = [al.index(v) for v in allv if v in set(subj.test_idx.tolist())]
        info["shells"][s] = {"n_train": len(tr), "lmax": lmax, "steps": step, "fit_seconds": fit_s,
                             "sec_per_epoch": fit_s / max(1, len(hist)) if not a.max_steps else fit_s / step * nb,
                             "loss_hist": hist, "psnr_train": ps([al.index(v) for v in tr]),
                             "psnr_val": ps([al.index(v) for v in va]), "psnr_test_input_run": ps(te)}
        r = info["shells"][s]
        print(f"  shell {s}: fit {fit_s:.0f}s ({r['sec_per_epoch']:.0f} s/epoch); PSNR train {r['psnr_train']:.2f} "
              f"val {r['psnr_val']:.2f} test {r['psnr_test_input_run']:.2f}", flush=True)
        del net, opt, Y
    save_raw_prediction(subj, att, a.out, clip=False)
    info["total_seconds"] = time.time() - t0
    (a.out / "baseline_info.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"wrote {a.out} ({info['total_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
