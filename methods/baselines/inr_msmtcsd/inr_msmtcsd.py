"""MSMT-CSD INR competitor (Hendriks, Vilanova & Chamberland, Imaging Neuroscience 2025; github.com/tomhend/MSMT-CSD_INR,
commit in ext/MSMT-CSD_INR/COMMIT.txt, upstream code unmodified) as method `inr_msmtcsd`.

Leak-free inputs: b0 + TRAIN volumes of the split (bvals rounded to the nominal shells, which the upstream dataset requires),
WM/GM/CSF responses from `dwi2response dhollander` on the same volumes (reused from the msmt_csd baseline when present),
training voxels = mask_full (as v8). Hyperparameters = upstream configs/example_config_multi.yaml (Fourier features
sigma 4 / 5000 encodings, 4 x 1024 MLP, lmax 8, lr 1e-4, StepLR 0.99, 30 epochs, batch 500, fod_rescale, scale_data).
Runtime patches (no upstream file is edited):
  * loss: upstream weights the single mean-b0 target by (n_dirs - 1) / 2, i.e. the per-shell direction count for b0 + 2
    equal shells; generalized to (n_dirs - 1) / n_shells (identical for 2 shells; our splits have equal train dirs per shell).
  * scipy >= 1.15 removed scipy.special.sph_harm: shimmed with sph_harm_y (same function, argument order swapped).
  * wandb is imported but only used when log_freq > 0 (0 here): stubbed.
Prediction: the trained field is queried at every mask_full voxel and the upstream forward model (SignalMultishell: WM FOD
convolved with the per-shell WM response + GM/CSF isotropic terms, in the upstream SH basis and bvec frame) is evaluated
at ALL directions of every shell, rescaled by the upstream per-shell scale -> raw signal -> attenuation / max(mean b0, 50).
The own WM FOD is resampled on a dense sphere and refit in MRtrix tournier07 / scanner frame (same frame transform as
hq_fodf.py's --own) -> wmfod.nii.gz, scored by hq_fodf_v9.py --mrtrix.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.special

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ANGULAR_SR"])
UP = Path(os.environ["THIRD_PARTY"]) / "MSMT-CSD_INR"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/sparse_bench"))

from common import attenuation, save_raw_prediction, write_json  # noqa: E402
from sb_common import load_subject_tag  # noqa: E402

if not hasattr(scipy.special, "sph_harm"):
    scipy.special.sph_harm = lambda m, n, theta, phi: scipy.special.sph_harm_y(n, m, phi, theta)
sys.modules.setdefault("wandb", types.SimpleNamespace(watch=None, log=None, Image=None, init=None, config=None))
sys.path.insert(0, str(UP))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import loss_functions  # noqa: E402
from datasets import create_input_space_prop, get_dataset  # noqa: E402
from diffusion_calculator import SignalMultishell, create_y_mat  # noqa: E402
from ml_utils import Trainer  # noqa: E402
from models import get_model  # noqa: E402
from output_calculators import get_output_calculator  # noqa: E402
from utils import cartesian_to_spherical  # noqa: E402

TISSUES = ("wm", "gm", "csf")


def neg_con_mse_loss_ms_nshell(output, labels, neg_values, _lambda, n_shells, *args, **kwargs):
    n_grads = (labels.shape[-1] - 1) / n_shells
    loss = (output - labels) ** 2
    loss[:, -1] = loss[:, -1] * n_grads
    loss = loss.sum(dim=1).mean()
    loss += (neg_values ** 2).sum(dim=1).mean() * 1
    return loss


def upstream_basis(dirs: np.ndarray, lmax: int) -> np.ndarray:
    """The upstream SH basis evaluated at unit vectors (as in SignalMultishell)."""
    s = cartesian_to_spherical(dirs)
    return create_y_mat(s[:, 2], s[:, 1], lmax).numpy().astype(np.float64)


def fod_to_mrtrix(coef: np.ndarray, affine: np.ndarray, lmax: int = 8) -> np.ndarray:
    """(V, 45) upstream-basis FOD in the FSL bvec frame -> MRtrix tournier07 in the scanner frame (exact for lmax 8)."""
    from dipy.data import get_sphere
    from dipy.reconst.shm import real_sh_tournier
    u = get_sphere(name="repulsion724").vertices
    v = u.copy()
    if np.linalg.det(affine[:3, :3]) > 0:  # FSL bvec convention, as MRtrix -fslgrad import (cf. hq_fodf.own_to_mrtrix)
        v[:, 0] = -v[:, 0]
    M3 = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    w = v @ M3.T
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    Bu = upstream_basis(u, lmax)                                     # (n, 45)
    th, ph = np.arccos(np.clip(w[:, 2], -1, 1)), np.arctan2(w[:, 1], w[:, 0])
    Bt = real_sh_tournier(lmax, th, ph, legacy=False)[0]             # (n, 45)
    T = np.linalg.pinv(Bt) @ Bu                                      # tournier = T @ upstream
    return coef @ T.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="inr_msmtcsd")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results_v8" / args.subject / args.tag / args.name
    if (out / "predicted_full.nii.gz").exists() and not args.force:
        print(f"{out}/predicted_full.nii.gz exists, skipping")
        return
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()
    subj = load_subject_tag(args.subject, args.tag)
    m = subj.mask
    shells = [int(s) for s in subj.shells]
    work = HERE / "work" / args.name / f"{args.subject}_{args.tag}"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    keep = np.concatenate([subj.b0_idx, subj.train_idx])
    nominal = np.array([0 if i in set(subj.b0_idx.tolist()) else subj.shell_of[int(i)] for i in keep])
    nib.save(nib.Nifti1Image(subj.data[..., keep], subj.img.affine), str(work / "train.nii.gz"))
    np.savetxt(work / "train.bval", nominal[None], fmt="%d")
    np.savetxt(work / "train.bvec", subj.bvecs[keep].T, fmt="%.8f")
    nib.save(nib.Nifti1Image(m.astype(np.uint8), subj.img.affine), str(work / "mask.nii.gz"))

    rsrc = ROOT / "results_v8" / args.subject / args.tag / "msmt_csd"
    if not all((rsrc / f"{t}.txt").exists() for t in TISSUES):
        rsrc = work
        with tempfile.TemporaryDirectory() as td:
            subprocess.run([os.environ["MRTRIX_BIN"] + "/mrconvert", work / "train.nii.gz", f"{td}/in.mif", "-fslgrad",
                            work / "train.bvec", work / "train.bval", "-quiet", "-force"], check=True)
            subprocess.run([os.environ["MRTRIX_BIN"] + "/dwi2response", "dhollander", f"{td}/in.mif",
                            *(work / f"{t}.txt" for t in TISSUES), "-mask", subj.data_dir / "mask_full.nii.gz",
                            "-quiet", "-force"], check=True)
    for t in TISSUES:
        (work / f"{t}.txt").write_text((rsrc / f"{t}.txt").read_text()) if rsrc != work else None
        (out / f"{t}.txt").write_text((work / f"{t}.txt").read_text())

    W, H, D = m.shape
    cfg = {"model_name": "multishell", "output_calculator": "multishell", "loss_function_name": "multishell_csd_loss",
           "gaussian_encoding": True, "fod_rescale": True, "dataset_name": "multishell", "bval_delta": 100,
           "shells": [0] + shells, "scale_data": True, "scheduler": True, "width": W, "height": H, "depth": D,
           "log_freq": 0,
           "paths": {"mask": str(work / "mask.nii.gz"), "fsl_bvecs": str(work / "train.bvec"),
                     "fsl_bvals": str(work / "train.bval"), "wm_response": str(work / "wm.txt"),
                     "gm_response": str(work / "gm.txt"), "csf_response": str(work / "csf.txt"),
                     "nifti": str(work / "train.nii.gz")},
           "train_cfg": {"lmax": 8, "lpos": 5000, "n_layers": 4, "hidden_dim": 1024, "lr": 1e-4, "epochs": args.epochs,
                         "batch_size": 500, "lambda": 0, "slice_id": 45, "sigma": 4}}
    (work / "config.json").write_text(json.dumps(cfg, indent=2))
    tc = cfg["train_cfg"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = get_model(cfg)
    dataset = get_dataset(cfg)
    loader = DataLoader(dataset, batch_size=tc["batch_size"], shuffle=True, num_workers=2, drop_last=True)
    loss_fn = lambda o, l, **kw: neg_con_mse_loss_ms_nshell(o, l, _lambda=0.0, n_shells=len(shells), **kw)  # noqa: E731
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.99)
    oc = get_output_calculator(cfg, dataset=dataset, device=device)
    trainer = Trainer(model=model, dataset=dataset, dataloader=loader, loss_fn=loss_fn, optimizer=opt, device=device,
                      epochs=tc["epochs"], l_max=tc["lmax"], data_shape=(W, H, D), output_calculator=oc, log_freq=0,
                      lambda_=0, slice_id=0, scheduler=sched)
    print(f"{args.subject}/{args.tag}: {len(dataset)} voxels, targets {dataset.output_tensor.shape[1]} "
          f"(train dirs {len(subj.train_idx)} + mean b0), shells {cfg['shells']}, device {device}", flush=True)
    t_fit = time.time()
    trainer.train()
    t_fit = time.time() - t_fit
    torch.save(trainer.model.state_dict(), work / "model.pt")

    # query the field at mask_full voxels (same coordinate convention as training)
    coords = create_input_space_prop(W, H, D)[torch.from_numpy(m)]
    trainer.model.eval()
    with torch.no_grad():
        coef = torch.cat([trainer.model(c.to(device)).cpu() for c in coords.split(20000)]).numpy().astype(np.float64)

    # forward model at all diffusion directions, per-shell upstream scale
    diff = subj.diff_idx
    shell_list = np.array(cfg["shells"])
    bval_idx = [int(np.where(shell_list == subj.shell_of[int(i)])[0][0]) for i in diff]
    calc = SignalMultishell(tc["lmax"], dataset.get_response(), bval_idx, cart_bvec=subj.bvecs[diff], device="cpu",
                            fod_rescale=True)
    scale = {int(b): float(s) for b, s in zip(dataset.get_bvals(), dataset.get_scale())}
    with torch.no_grad():
        sig = torch.cat([calc.compute_signal_from_coeff(c) for c in torch.from_numpy(coef).float().split(50000)]).numpy()
    sig = sig * np.array([scale[subj.shell_of[int(i)]] for i in diff])[None]
    b0s = subj.b0_safe[m]
    att = sig / b0s[:, None]
    # training-direction fit (sanity) and val PSNR
    col = {int(v): k for k, v in enumerate(diff)}
    fit = {}
    for nm, idx in (("train", subj.train_idx), ("val", subj.val_idx)):
        g = attenuation(subj.data, subj.b0_safe, idx)[m]
        fit[f"{nm}_psnr"] = float(10 * np.log10(1 / np.mean((np.clip(att[:, [col[int(i)] for i in idx]], 0, 1) - g) ** 2)))
    c0 = SignalMultishell(tc["lmax"], dataset.get_response(), [0], cart_bvec=np.array([[1.0, 0, 0]]), device="cpu",
                          fod_rescale=True)
    with torch.no_grad():
        b0_pred = c0.compute_signal_from_coeff(torch.from_numpy(coef).float()).numpy()[:, 0] * scale[0]
    save_raw_prediction(subj, att.astype(np.float32), out)

    fod = np.zeros(m.shape + (45,), np.float32)
    fod[m] = fod_to_mrtrix(coef[:, :45], subj.img.affine).astype(np.float32)
    nib.save(nib.Nifti1Image(fod, subj.img.affine), str(out / "wmfod.nii.gz"))
    for k, t in ((45, "gm"), (46, "csf")):
        v = np.zeros(m.shape, np.float32)
        v[m] = coef[:, k]
        nib.save(nib.Nifti1Image(v, subj.img.affine), str(out / f"{t}.nii.gz"))
    sanity = {}
    ref = ROOT / "results_v8" / args.subject / args.tag / "msmt_csd" / "wmfod.nii.gz"
    if ref.exists():  # ACC of own FOD vs voxelwise MSMT-CSD WM FOD (same responses): checks the basis/frame conversion
        r = np.asarray(nib.load(str(ref)).dataobj, np.float32)[m]
        nr = r.shape[1]
        a, b = fod[m][:, 1:nr], r[:, 1:]
        ok = (np.linalg.norm(a, axis=1) > 1e-6) & (np.linalg.norm(b, axis=1) > 1e-6)
        sanity["acc_vs_voxelwise_msmt_wmfod"] = float(np.mean(np.sum(a[ok] * b[ok], 1) /
                                                              (np.linalg.norm(a[ok], axis=1) * np.linalg.norm(b[ok], axis=1))))
    info = {"method": args.name, "subject": args.subject, "tag": args.tag, "upstream": "github.com/tomhend/MSMT-CSD_INR",
            "upstream_commit": (UP / "COMMIT.txt").read_text().strip() if (UP / "COMMIT.txt").exists() else None,
            "inputs": "b0 + train volumes only; mask_full voxels", "responses_from": str(rsrc), "config": cfg,
            "fit_seconds": t_fit, "total_seconds": time.time() - t0, "fit": fit, "sanity": sanity,
            "per_shell_scale": scale, "device": device, "seed": args.seed,
            "b0_model_vs_measured_rel_err": float(np.median(np.abs(b0_pred - subj.b0_mean[m]) /
                                                            np.maximum(subj.b0_mean[m], 50)))}
    write_json(info, out / "baseline_info.json")
    print(f"  fit {t_fit:.0f}s; train PSNR {fit['train_psnr']:.2f} val PSNR {fit['val_psnr']:.2f}; sanity {sanity}; "
          f"b0 rel err {info['b0_model_vs_measured_rel_err']:.3f}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
