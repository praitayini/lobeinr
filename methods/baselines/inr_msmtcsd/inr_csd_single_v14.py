"""Single-shell CSD INR (Hendriks et al., upstream configs/example_config.yaml) for single-shell v14 splits (clin20).

Upstream code unchanged (ext/MSMT-CSD_INR via baselines_v9/inr_msmtcsd.py, whose runtime shims are reused: scipy sph_harm,
wandb stub). Config = example_config.yaml: model fod (WM fODF only), dataset/output calculator singleshell, loss
singleshell_csd_loss, Fourier features sigma 4 / 5000, 4 x 1024 MLP, lmax 8, lr 1e-4, StepLR 0.99, 30 epochs, batch 500,
fod_rescale, scale_data; shell = the split's single DW shell (+-100). The upstream single-shell model fits only that shell's
DW volumes (no b0 term). Inputs: TRAIN volumes of that shell; mask_full voxels. Response: one zonal row (upstream reads
row 0) = the shell's row of the dhollander WM response in results_v14/<S>/<T>/msmt_csd (b0 + train).
Prediction: SignalSingleShell at every DW direction x upstream scale -> attenuation / max(mean measured b0, 50).
Own fODF -> wmfod.nii.gz (tournier07, scanner frame).  Usage: inr_csd_single_v14.py --subject S --tag T [--epochs 30]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np

E = Path(__file__).resolve().parent
ROOT = Path(os.environ["ANGULAR_SR"])
spec = importlib.util.spec_from_file_location("inr_msmtcsd", E / "inr_msmtcsd.py")
V9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V9)   # applies the shims and puts the upstream code on sys.path

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from datasets import create_input_space_prop, get_dataset  # noqa: E402
from diffusion_calculator import SignalSingleShell  # noqa: E402
from loss_functions import get_loss_function  # noqa: E402
from ml_utils import Trainer  # noqa: E402
from models import get_model  # noqa: E402
from output_calculators import get_output_calculator  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="inr_msmtcsd")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results_v14" / a.subject / a.tag / a.name
    if (out / "predicted_full.nii.gz").exists() and not a.force:
        print("exists, skipping")
        return
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    subj = V9.load_subject_tag(E / "staged" / a.subject / a.tag, a.tag)
    m = subj.mask
    shells = [int(s) for s in subj.shells]
    assert len(shells) == 1, shells
    sh = shells[0]
    work = E / "work" / a.name / f"{a.subject}_{a.tag}"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    keep = np.concatenate([subj.b0_idx, subj.train_idx])
    nominal = np.array([0 if i in set(subj.b0_idx.tolist()) else subj.shell_of[int(i)] for i in keep])
    nib.save(nib.Nifti1Image(subj.data[..., keep], subj.img.affine), str(work / "train.nii.gz"))
    np.savetxt(work / "train.bval", nominal[None], fmt="%d")
    np.savetxt(work / "train.bvec", subj.bvecs[keep].T, fmt="%.8f")
    nib.save(nib.Nifti1Image(m.astype(np.uint8), subj.img.affine), str(work / "mask.nii.gz"))

    src = ROOT / "results_v14" / a.subject / a.tag / "msmt_csd" / "wm.txt"
    txt = src.read_text()
    hdr = re.search(r"#\s*Shells:\s*(.*)", txt)
    rshells = [float(x) for x in hdr.group(1).replace(",", " ").split()]
    rows = np.loadtxt(src, comments="#", ndmin=2)
    row = rows[int(np.argmin(np.abs(np.array(rshells) - sh)))]
    (work / "resp.txt").write_text(" ".join(f"{x:.6f}" for x in row) + "\n")
    (out / "resp.txt").write_text((work / "resp.txt").read_text())

    W, H, D = m.shape
    cfg = {"model_name": "fod", "output_calculator": "singleshell", "loss_function_name": "singleshell_csd_loss",
           "gaussian_encoding": True, "fod_rescale": True, "dataset_name": "singleshell", "bval_delta": 100,
           "shells": [sh], "scale_data": True, "scheduler": True, "width": W, "height": H, "depth": D, "log_freq": 0,
           "paths": {"mask": str(work / "mask.nii.gz"), "fsl_bvecs": str(work / "train.bvec"),
                     "fsl_bvals": str(work / "train.bval"), "response": str(work / "resp.txt"),
                     "nifti": str(work / "train.nii.gz")},
           "train_cfg": {"lmax": 8, "lpos": 5000, "n_layers": 4, "hidden_dim": 1024, "lr": 1e-4, "epochs": a.epochs,
                         "batch_size": 500, "lambda": 0, "slice_id": 45, "sigma": 4}}
    (work / "config.json").write_text(json.dumps(cfg, indent=2))
    tc = cfg["train_cfg"]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = get_model(cfg)
    dataset = get_dataset(cfg)
    loader = DataLoader(dataset, batch_size=tc["batch_size"], shuffle=True, num_workers=2, drop_last=True)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.99)
    oc = get_output_calculator(cfg, dataset=dataset, device=device)
    trainer = Trainer(model=model, dataset=dataset, dataloader=loader, loss_fn=get_loss_function(cfg), optimizer=opt,
                      device=device, epochs=tc["epochs"], l_max=tc["lmax"], data_shape=(W, H, D), output_calculator=oc,
                      log_freq=0, lambda_=0, slice_id=0, scheduler=sched)
    print(f"{a.subject}/{a.tag}: {len(dataset)} voxels, shell {sh}, {dataset.output_tensor.shape[1]} DW targets", flush=True)
    t_fit = time.time()
    trainer.train()
    t_fit = time.time() - t_fit
    torch.save(trainer.model.state_dict(), work / "model.pt")

    coords = create_input_space_prop(W, H, D)[torch.from_numpy(m)]
    trainer.model.eval()
    with torch.no_grad():
        coef = torch.cat([trainer.model(c.to(device)).cpu() for c in coords.split(20000)]).numpy().astype(np.float64)
    diff = subj.diff_idx
    calc = SignalSingleShell(tc["lmax"], dataset.get_response(), cart_bvec=subj.bvecs[diff], device="cpu", fod_rescale=True)
    with torch.no_grad():
        sig = torch.cat([calc.compute_signal_from_coeff(c) for c in torch.from_numpy(coef).float().split(50000)]).numpy()
    sig = sig * float(dataset.get_scale())
    b0s = subj.b0_safe[m]
    att = sig / b0s[:, None]
    col = {int(v): k for k, v in enumerate(diff)}
    fit = {}
    for nm, idx in (("train", subj.train_idx), ("val", subj.val_idx)):
        g = V9.attenuation(subj.data, subj.b0_safe, idx)[m]
        fit[f"{nm}_psnr"] = float(10 * np.log10(1 / np.mean((np.clip(att[:, [col[int(i)] for i in idx]], 0, 1) - g) ** 2)))
    V9.save_raw_prediction(subj, att.astype(np.float32), out)
    fod = np.zeros(m.shape + (45,), np.float32)
    fod[m] = V9.fod_to_mrtrix(coef[:, :45], subj.img.affine).astype(np.float32)
    nib.save(nib.Nifti1Image(fod, subj.img.affine), str(out / "wmfod.nii.gz"))
    info = {"method": a.name, "variant": "single-shell CSD INR (upstream example_config.yaml)",
            "upstream_commit": (V9.UP / "COMMIT.txt").read_text().strip(), "config": cfg, "response_from": str(src),
            "inputs": f"train volumes of shell {sh} (upstream single-shell model has no b0 term); mask_full voxels",
            "fit_seconds": t_fit, "total_seconds": time.time() - t0, "fit": fit, "device": device, "seed": a.seed}
    V9.write_json(info, out / "baseline_info.json")
    print(f"  fit {t_fit:.0f}s; train PSNR {fit['train_psnr']:.2f} val PSNR {fit['val_psnr']:.2f}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
