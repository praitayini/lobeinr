"""NODF (Consagra et al. 2024, MedIA 93:103105) on one shell of a staged split, per-shell.

Upstream: ext/NODF @ 760fe060 (Siren, Matern prior, the PMLE objective, FVRF posterior, Algorithm 3 hyper-parameter
selection). Same maths as upstream example.py; three engineering changes, all numerically equivalent or documented:
  1. PMLE loop with GPU-resident tensors and randperm batches (upstream iterates a per-item torch Dataset; at ~0.9M
     voxels x 2000 epochs the Python collate dominates). Loss identical: mean masked MSE + lambda_c mean(c^2 diag R).
  2. FVRF posterior mean / predictive covariance vectorised (upstream loops over voxels): mean_v = Xi_v @ W.
  3. BO over lambda_c uses the Ax >= 1.0 API (upstream uses the removed AxClient(minimize=...) call); same search space
     (log-uniform [1e-9, 1e-1]), same objective (held-out-voxel SSE on the observed directions).
--select valdir (not upstream): the BO objective is the SSE at the split's held-out VAL directions of the shell with
the model trained on all voxels. Upstream's voxel hold-out keeps the same 6 directions, so it cannot penalise angular
overfitting of the order-8 field; valdir is the same val-direction tuning every other baseline gets.
Protocol: --select valdir runs ONCE per shell on the dev subject (--save-lambda lambda_dev.json); held-out subjects and
the phantom use --lambda-file lambda_dev.json (fixed), like our own method, which was tuned on dev only.
--readout pmle (not upstream): use the PMLE network output instead of the FVRF posterior mean. The calibration ranks
(sigma2_mu, sigma2_w) by in-sample likelihood on the observed directions, picks the weakest prior, and the last-layer
update then refits the 6 observed directions (dev b3000 slab, val PSNR: posterior 15.8 vs network 19.4).
Posterior calibration (sigma2_mu, sigma2_w grid of upstream) uses a random subsample of the calibration voxels
(--calib-sub) because the in-sample predictive likelihood is only needed to rank 25 grid points.

Output, per shell s: predicted attenuation at EVERY direction of shell s (train, val, test) = Phi(g) T^-1 c(x), i.e. the
signal implied by NODF's Funk-Radon ODF (T = diag P_l(0) is invertible for even l, so no information is lost), written
into OUT/shells/b<s>.npz; nodf_assemble (this script, --assemble) merges shells into OUT/predicted_full.nii.gz
(raw order, measured b0 copied, attenuation x floored b0 = common_v11.save_raw_prediction) for the MSMT-CSD refit.
The ODF itself (descoteaux07 legacy basis, bvec frame) is saved as OUT/shells/odf_b<s>.nii.gz.

Usage: nodf_run.py --data-dir STAGED --split sp6 --shell 3000 --out PRED [--lambda-c X | --n-bo 20] [--epochs 2000]
       nodf_run.py --data-dir STAGED --split sp6 --out PRED --assemble
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ["THIRD_PARTY"]) / "NODF"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/needlet_v14"))

from common_v11 import load_subject, save_raw_prediction  # noqa: E402
from dipy.reconst.shm import real_sym_sh_basis, sph_harm_ind_list  # noqa: E402
from models.representation import Siren  # noqa: E402
from utility.utility import (get_signal_transformation, matern_spec_density,  # noqa: E402
                             measurement_error_var_estimator)


def cart2polar(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return np.arccos(np.clip(v[:, 2], -1, 1)), np.arctan2(v[:, 1], v[:, 0])


def basis(v: np.ndarray, order: int) -> np.ndarray:
    pol, az = cart2polar(v)
    return real_sym_sh_basis(order, pol, az)[0]


def pmle(model, X, Y, Phi, Rdiag, lam, epochs, batch_frac, lr, log=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = X.shape[0]
    bs = N // batch_frac
    hist = []
    for ep in range(epochs):
        perm = torch.randperm(N, device=X.device)
        for b in range(batch_frac):
            idx = perm[b * bs:(b + 1) * bs]
            c = model(X[idx])["model_out"]
            l2 = ((c @ Phi.T - Y[idx]) ** 2).mean()
            prior = lam * torch.mean((c ** 2) * Rdiag)
            loss = l2 + prior
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if log is not None and (ep % 100 == 0 or ep == epochs - 1):
            hist.append((ep, float(l2), float(prior)))
            print(f"    ep {ep} l2 {float(l2):.3e} prior {float(prior):.3e}", flush=True)
    return hist


@torch.no_grad()
def feats(model, X, chunk=200000):
    eta = model.get_basis()
    xi = torch.cat([eta(X[i:i + chunk]) for i in range(0, len(X), chunk)])
    c0 = torch.cat([model(X[i:i + chunk])["model_out"][:, :1] for i in range(0, len(X), chunk)])
    return xi, c0


@torch.no_grad()
def fvrf(xi, c0, Y, Phi, Rdiag, s2e, s2w):
    """Upstream FVRF: posterior of the last-layer weights W (r x K-1) given Xi (N x r) and centred data."""
    K = Phi.shape[1]
    r = xi.shape[1]
    P1 = Phi[:, 1:].double()
    Yc = (Y - c0 @ Phi[:, :1].T).double()
    xd = xi.double()
    Lam = (1 / s2e) * ((s2e / s2w) * torch.kron(torch.eye(r, device=xi.device, dtype=torch.float64), torch.diag(Rdiag[1:]).double())
                       + torch.kron(xd.T @ xd, P1.T @ P1))
    Linv = torch.linalg.inv(Lam)
    pyz = (P1.T @ Yc.T @ xd).T.reshape(-1, 1)
    w = ((1 / s2e) * Linv @ pyz).reshape(r, K - 1)
    return w, Linv


@torch.no_grad()
def pred_loglik(xi, c0, Y, Phi, w, Linv, s2e, s2mu):
    """Upstream post_calibration log-likelihood: N(Y | c Phi^T, Phi Cov_c Phi^T + s2e I) summed over voxels."""
    r, K1 = w.shape
    M = Phi.shape[0]
    P1 = Phi[:, 1:].double()
    L4 = Linv.reshape(r, K1, r, K1)
    Lp = torch.einsum("ma,jakb,nb->jmkn", P1, L4, P1)
    xd = xi.double()
    cov = torch.einsum("vj,jmkn,vk->vmn", xd, Lp, xd)
    p0 = Phi[:, :1].double()
    cov = cov + s2mu * (p0 @ p0.T)[None] + s2e * torch.eye(M, device=xi.device, dtype=torch.float64)[None]
    mean = torch.cat([c0.double(), xd @ w], 1) @ Phi.double().T
    d = torch.distributions.MultivariateNormal(mean, covariance_matrix=cov)
    return float(d.log_prob(Y.double()).sum())


def run_shell(a):
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    subj = load_subject(a.data_dir, split_tag=a.split)
    m = subj.mask
    tr = subj.shell_vols(a.shell, subj.train_idx)
    allv = subj.shell_vols(a.shell)
    va = subj.shell_vols(a.shell, subj.val_idx)
    assert len(tr) >= 1, f"no train volumes on shell {a.shell}"
    b0 = subj.b0_safe
    Yall = subj.data[m] / b0[m][:, None]
    sigma2 = float(measurement_error_var_estimator(subj.data[..., subj.b0_idx], mask=m))
    nx, ny, nz = m.shape
    XX, YY, ZZ = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), np.linspace(0, 1, nz), indexing="ij")
    V = np.column_stack((XX[m], YY[m], ZZ[m])).astype(np.float32)
    if a.max_vox:
        # smoke: a contiguous axial slab around the centre so the field is still spatially coherent
        zc = np.argwhere(m)[:, 2]
        mid = int(np.median(zc))
        keep = np.abs(zc - mid) <= a.max_vox
        V, Yall = V[keep], Yall[keep]
    else:
        keep = None
    K = (a.sh_order + 1) * (a.sh_order + 2) // 2
    _, n = sph_harm_ind_list(a.sh_order)
    Tinv = get_signal_transformation(n)
    Phi_np = basis(subj.bvecs[tr], a.sh_order) @ Tinv
    Phi = torch.from_numpy(Phi_np).float().to(dev)
    Rdiag = torch.from_numpy(1 / matern_spec_density(np.sqrt(n * (n + 1)), a.rho, a.nu)).float().to(dev)
    X = torch.from_numpy(V).to(dev)
    col = {int(v): k for k, v in enumerate(range(subj.data.shape[-1]))}
    Y = torch.from_numpy(Yall[:, [col[int(i)] for i in tr]].astype(np.float32)).to(dev)
    Yv = torch.from_numpy(Yall[:, list(va)].astype(np.float32)).to(dev)
    Phi_v = torch.from_numpy(basis(subj.bvecs[va], a.sh_order) @ Tinv).float().to(dev)
    N = len(X)
    print(f"shell {a.shell}: {len(tr)} train dirs, {len(va)} val, {len(allv)} total; {N} voxels; sigma2_e {sigma2:.3e}; "
          f"device {dev}", flush=True)
    mk = lambda: Siren(in_features=3, out_features=K, hidden_features=a.r, hidden_layers=a.depth,  # noqa: E731
                       outermost_linear=True).to(dev)
    info = {"shell": a.shell, "n_train_dirs": len(tr), "n_vox": N, "sigma2_e": sigma2, "args": vars(a) | {
        "data_dir": str(a.data_dir), "out": str(a.out)}}
    tsel = time.time()
    if a.lambda_c is None and a.lambda_file is not None:
        a.lambda_c = float(json.loads(a.lambda_file.read_text())[str(a.shell)]["lambda_c"])
    if a.lambda_c is not None:
        lam = a.lambda_c
        info["lambda_select"] = {"mode": "fixed", "lambda_file": str(a.lambda_file) if a.lambda_file else None}
    else:
        from ax.api.client import Client
        from ax.api.configs import RangeParameterConfig
        cl = Client(random_seed=a.seed)
        cl.configure_experiment(parameters=[RangeParameterConfig(name="lambda_c", parameter_type="float",
                                                                 bounds=(1e-9, 1e-1), scaling="log")])
        cl.configure_optimization(objective="-sse")
        trials = []
        if a.bo_slab:   # lambda search on a central axial slab (both loss terms are means, so lambda does not scale with N)
            zc = torch.from_numpy(np.argwhere(m)[:, 2] if keep is None else np.argwhere(m)[keep][:, 2]).to(dev)
            bsel = torch.nonzero((zc - zc.float().median()).abs() <= a.bo_slab).squeeze(1)
        else:
            bsel = torch.arange(N, device=dev)
        Xb, Yb, Yvb, Nb = X[bsel], Y[bsel], Yv[bsel], len(bsel)
        for it in range(a.n_bo):
            (ti, p), = cl.get_next_trials(max_trials=1).items()
            perm = torch.randperm(Nb, device=dev)
            ntr = int(Nb * a.train_prop)
            itr, ite = perm[:ntr], perm[ntr:]
            torch.manual_seed(a.seed + it)
            mdl = mk()
            if a.select == "voxel":   # upstream Algorithm 3: held-out voxels, observed directions
                pmle(mdl, Xb[itr], Yb[itr], Phi, Rdiag, p["lambda_c"], a.bo_epochs or a.epochs, a.batch_frac, a.lr)
                with torch.no_grad():
                    sse = float(((Yb[ite] - mdl(Xb[ite])["model_out"] @ Phi.T) ** 2).sum())
            else:                     # valdir: all (slab) voxels, held-out VAL directions of the shell
                pmle(mdl, Xb, Yb, Phi, Rdiag, p["lambda_c"], a.bo_epochs or a.epochs, a.batch_frac, a.lr)
                with torch.no_grad():
                    sse = float(sum(((Yvb[i:i + 200000] - mdl(Xb[i:i + 200000])["model_out"] @ Phi_v.T) ** 2).sum()
                                    for i in range(0, Nb, 200000)))
            cl.complete_trial(trial_index=ti, raw_data={"sse": sse})
            trials.append((p["lambda_c"], sse))
            print(f"  BO {it}: lambda_c {p['lambda_c']:.3e} SSE {sse:.4f} ({time.time() - tsel:.0f}s)", flush=True)
            del mdl
        lam = min(trials, key=lambda t: t[1])[0]
        info["lambda_select"] = {"mode": a.select, "n_bo": a.n_bo, "bo_slab": a.bo_slab, "bo_epochs": a.bo_epochs, "trials": trials, "seconds": time.time() - tsel}
    info["lambda_c"] = lam
    print(f"  lambda_c = {lam:.3e}", flush=True)
    if a.save_lambda is not None:   # dev-subject selection, reused (fixed) for held-out subjects and the phantom
        d = json.loads(a.save_lambda.read_text()) if a.save_lambda.exists() else {}
        d[str(a.shell)] = {"lambda_c": lam, "data_dir": str(a.data_dir), "select": a.select, "selection": info["lambda_select"]}
        a.save_lambda.write_text(json.dumps(d, indent=1, default=float))
    # final fit on (1 - calib_prop) voxels, calibration on the rest (upstream resample_data)
    torch.manual_seed(a.seed)
    perm = torch.randperm(N, device=dev)
    ncal = int(N * a.calib_prop)
    ical, itr = perm[:ncal], perm[ncal:]
    model = mk()
    tfit = time.time()
    hist = pmle(model, X[itr], Y[itr], Phi, Rdiag, lam, a.epochs, a.batch_frac, a.lr, log=True)
    info["fit_seconds"] = time.time() - tfit
    info["loss_hist"] = hist
    # posterior calibration (upstream grid), predictive likelihood on a calib subsample
    tcal = time.time()
    xc, c0c = feats(model, X[ical])
    sub = torch.randperm(len(ical), device=dev)[:a.calib_sub]
    s2mus, s2ws = (1e-4, 1e-3, 5e-3, 1e-2, 5e-2), (1e-1, 2e-1, 3e-1, 4e-1, 5e-1)
    best, grid = None, []
    for sw in s2ws:
        w, Linv = fvrf(xc, c0c, Y[ical], Phi, Rdiag, sigma2, sw)
        for smu in s2mus:
            ll = pred_loglik(xc[sub], c0c[sub], Y[ical][sub], Phi, w, Linv, sigma2, smu)
            grid.append((smu, sw, ll))
            if best is None or ll > best[2]:
                best = (smu, sw, ll)
    info["calib"] = {"grid": grid, "sigma2_mu": best[0], "sigma2_w": best[1], "seconds": time.time() - tcal}
    print(f"  calibrated sigma2_mu {best[0]} sigma2_w {best[1]} ({time.time() - tcal:.0f}s)", flush=True)
    # posterior mean over all voxels (upstream: FVRF built on all observed voxels, evaluated there)
    xa, c0a = feats(model, X)
    w, _ = fvrf(xa, c0a, Y, Phi, Rdiag, sigma2, best[1])
    coef = torch.cat([c0a.double(), xa.double() @ w], 1).float().cpu().numpy()   # ODF SH (descoteaux07 legacy)
    net_coef = torch.cat([model(X[i:i + 200000])["model_out"].detach() for i in range(0, N, 200000)]).cpu().numpy()
    Ball = basis(subj.bvecs[allv], a.sh_order) @ Tinv
    if a.readout == "pmle":   # the penalised-MLE field itself (= posterior mode of the network fit), no FVRF update
        coef = net_coef
    att = coef @ Ball.T
    va_cols = [list(allv).index(i) for i in va]
    tr_cols = [list(allv).index(i) for i in tr]
    Ym = Yall[:, allv]
    psnr = lambda p, g: float(10 * np.log10(1 / np.mean((np.clip(p, 0, 1) - np.clip(g, 0, 1)) ** 2)))  # noqa: E731
    info["readout"] = a.readout
    info["psnr"] = {"train": psnr(att[:, tr_cols], Ym[:, tr_cols]), "val": psnr(att[:, va_cols], Ym[:, va_cols]),
                    "val_net_only": psnr((net_coef @ Ball.T)[:, va_cols], Ym[:, va_cols])}
    test = [i for i in allv if i in set(subj.test_idx.tolist())]
    te_cols = [list(allv).index(i) for i in test]
    info["psnr"]["test_measured_input_run"] = psnr(att[:, te_cols], Ym[:, te_cols])
    print(f"  PSNR train {info['psnr']['train']:.2f} val {info['psnr']['val']:.2f} (net-only {info['psnr']['val_net_only']:.2f}) "
          f"test {info['psnr']['test_measured_input_run']:.2f}", flush=True)
    sd = a.out / "shells"
    sd.mkdir(parents=True, exist_ok=True)
    np.savez(sd / f"b{a.shell}.npz", vols=np.asarray(allv), att=att.astype(np.float32),
             keep=keep if keep is not None else np.zeros(0, bool))
    odf = np.zeros(m.shape + (K,), np.float32)
    if keep is None:
        odf[m] = coef
    else:
        tmp = np.zeros((m.sum(), K), np.float32)
        tmp[keep] = coef
        odf[m] = tmp
    nib.save(nib.Nifti1Image(odf, subj.img.affine), str(sd / f"odf_b{a.shell}.nii.gz"))
    info["total_seconds"] = time.time() - t0
    (sd / f"info_b{a.shell}.json").write_text(json.dumps(info, indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
    print(f"  done {info['total_seconds']:.0f}s", flush=True)


def assemble(a):
    """Write predicted_full from the per-shell fits; fail (rc 3) unless every shell of this setting is present."""
    import hashlib
    subj = load_subject(a.data_dir, split_tag=a.split)
    sd = a.out / "shells"
    expected = sorted(int(s) for s in subj.shells)
    missing = [s for s in expected if not (sd / f"b{s}.npz").exists()]
    if missing:
        print(f"ASSEMBLE FAILED: missing shells {missing} in {sd} (expected {expected})")
        sys.exit(3)
    derived = a.out / "derived_from_sp6.json"
    dinfo = json.loads(derived.read_text()) if derived.exists() else None
    att = np.zeros((subj.mask.sum(), len(subj.diff_idx)), np.float32)
    col = {int(v): k for k, v in enumerate(subj.diff_idx)}
    done, md5s = [], {}
    for s in expected:
        p = sd / f"b{s}.npz"
        md5s[str(s)] = hashlib.md5(p.read_bytes()).hexdigest()
        if dinfo is not None and "copy_md5" in dinfo and int(dinfo.get("shell", -1)) == s:
            assert dinfo["copy_md5"] == md5s[str(s)], f"shell b{s} changed after derive_ss"
        z = np.load(p)
        cols = [col[int(v)] for v in z["vols"]]
        if z["keep"].size:
            att[np.ix_(z["keep"], cols)] = z["att"]
        else:
            att[:, cols] = z["att"]
        done.append(s)
    assert done == expected, (done, expected)
    save_raw_prediction(subj, att, a.out, clip=False)
    (a.out / "assemble.json").write_text(json.dumps({"shells": done, "shell_npz_md5": md5s, "clip": False}))
    print(f"wrote {a.out}/predicted_full.nii.gz shells {done}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--split", default="sp6")
    ap.add_argument("--shell", type=int)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--sh-order", type=int, default=8)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--nu", type=float, default=1.5)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--bo-epochs", type=int, default=0, help="epochs per BO trial (0 = --epochs, upstream)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--train-prop", type=float, default=0.8)
    ap.add_argument("--batch-frac", type=int, default=1)
    ap.add_argument("--n-bo", type=int, default=20)
    ap.add_argument("--select", choices=["voxel", "valdir"], default="voxel",
                    help="lambda_c objective: voxel = upstream (held-out voxels); valdir = held-out val directions")
    ap.add_argument("--calib-prop", type=float, default=0.1)
    ap.add_argument("--calib-sub", type=int, default=20000)
    ap.add_argument("--lambda-c", type=float, default=None)
    ap.add_argument("--readout", choices=["posterior", "pmle"], default="posterior",
                    help="posterior = upstream FVRF posterior mean; pmle = the network's penalised-MLE output")
    ap.add_argument("--lambda-file", type=Path, default=None, help="per-shell fixed lambda_c (json from --save-lambda)")
    ap.add_argument("--save-lambda", type=Path, default=None, help="record the selected lambda_c for this shell in this json")
    ap.add_argument("--bo-slab", type=int, default=0, help="BO trials on the axial slab |z - z_mid| <= this (0 = all voxels)")
    ap.add_argument("--max-vox", type=int, default=0, help="smoke: keep axial slab |z - z_mid| <= this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.assemble:
        assemble(a)
    else:
        run_shell(a)


if __name__ == "__main__":
    main()
