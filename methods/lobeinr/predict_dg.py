"""lobeinr_inr_diagnosis: copy of needlet_v14/bridge/predict_bridge.py using train_dg's model_v11 / coords and the
TARGET=raw / PRED_CLIP flags (paper checkpoints predict exactly as before).
Predict all diffusion volumes with a trained Needlet v9 model (RICIAN models output the expected magnitude).

Writes OUT/predicted_full.nii.gz in the v7 eval format (raw scale = attenuation clipped [0, 1] x
max(mean b0, 50); measured b0 volumes; zeros outside mask_full; float32; .bval/.bvec copied),
OUT/fod_sh.nii.gz (the model's fODF, 45 coefs, DIPY descoteaux07 legacy=False; see fod_sh.json),
OUT/fiso.nii.gz, OUT/s0.nii.gz and OUT/predict_info.json.

Usage: predict_v8.py --run-dir RUN --data-dir DATA --out OUT [--split-tag TAG] [--checkpoint CKPT]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BR = Path(__file__).resolve().parents[2] / "shared/needlet_v14/bridge"
sys.path.insert(0, str(BR))
sys.path.insert(0, str(BR / "eval"))
sys.path.insert(0, str(HERE))

from common import load_subject, save_raw_prediction, write_json  # noqa: E402
from data_v11 import coords_of, nominal_shell  # noqa: E402
from model_v11 import NeuralFODF, rician_mean, sh_basis  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split-tag", default=None, help="default: the split the model was trained on")
    ap.add_argument("--batch-voxels", type=int, default=32768)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if (args.out / "predicted_full.nii.gz").exists() and not args.force:
        print(f"{args.out}/predicted_full.nii.gz exists, skipping")
        return

    ckpt_path = args.checkpoint or args.run_dir / "checkpoints" / "best_model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    tag = args.split_tag or cfg["split_tag"]
    if tag != cfg["split_tag"]:
        raise SystemExit(f"model trained on split {cfg['split_tag']}, asked for {tag}")
    if Path(ck["data_dir"]).resolve() != args.data_dir.resolve():
        raise SystemExit(f"checkpoint data_dir {ck['data_dir']} != --data-dir {args.data_dir}")
    subj = load_subject(args.data_dir, split_tag=tag)

    iso = ck.get("iso_table")
    model = NeuralFODF(cfg, np.asarray(ck["R_init"]), ck["shell_q"], ck["b_max"],
                       None if iso is None else np.asarray(iso)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    m = subj.mask.copy()
    if cfg.get("slab"):   # predict the training slab only (zeros elsewhere; scoring is restricted to the slab)
        z0, z1 = cfg["slab"]
        m[..., :z0] = False
        m[..., z1:] = False
    vox = np.argwhere(m)
    if cfg.get("coords", "axis") == "prop":
        from train_tf import coords_prop
        coords = torch.from_numpy(coords_prop(vox, m.shape)).to(device)
    else:
        coords = torch.from_numpy(coords_of(vox, m.shape)).to(device)
    att_scale = None
    if cfg.get("target", "att") == "raw":   # prediction in upstream units -> attenuation vs the floored measured b0
        att_scale = torch.from_numpy((cfg["c0_b0"] / np.maximum(subj.b0_mean[m], 50.0))[:, None].astype(np.float32)).to(device)
    b0n = np.clip(subj.b0_mean / max(ck["b0_scale"], 1.0), 0.0, 1.0).astype(np.float32)
    b0pad = torch.from_numpy(np.pad(b0n, 2, mode="constant")).to(device)
    vox_t = torch.from_numpy(vox).long().to(device)
    r = torch.arange(5, device=device)
    off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)

    diff = subj.diff_idx
    Y = torch.from_numpy(sh_basis(subj.bvecs[diff], cfg.get("sh_order", 8))[0]).to(device)
    shell_cols = []
    for si, sh in enumerate(ck["shells"]):
        cols = np.array([i for i, v in enumerate(diff) if nominal_shell(subj.bvals[v]) == sh])
        shell_cols.append((si, torch.from_numpy(cols).to(device)))
    covered = sum(len(c) for _, c in shell_cols)
    assert covered == len(diff), f"data has shells the model was not trained on ({covered}/{len(diff)})"

    n = len(vox)
    sa = ck["sigma_vol"][m] if ck.get("sigma_vol") is not None and cfg.get("rician", 0) else ck.get("sigma_abs", 0.0)
    if np.ndim(sa):
        sa = np.maximum(sa, 1e-3)
    sig = torch.from_numpy((sa / np.maximum(subj.b0_mean[m], 50.0))[:, None].astype(np.float32)).to(device)
    pred = np.zeros((n, len(diff)), np.float32)
    fod = np.zeros((n, model.n_coef), np.float32)
    fiso = np.zeros((n, model.n_iso), np.float32)
    s0 = np.zeros(n, np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch_voxels):
            idx = torch.arange(s, min(n, s + args.batch_voxels), device=device)
            patches = None
            if cfg["use_b0"]:
                p = vox_t[idx][:, None, :] + off[None]
                patches = b0pad[p[..., 0], p[..., 1], p[..., 2]].view(-1, 5, 5, 5)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
                o = model(coords[idx], patches)
            e = s + len(idx)
            for si, cols in shell_cols:
                pr = model.signal(o, si, Y[cols]).float()
                if att_scale is not None:
                    pr = pr * att_scale[idx]
                if cfg.get("rician", 0):
                    pr = rician_mean(pr, sig[idx], cfg.get('rician', 1))
                pred[s:e, cols.cpu().numpy()] = pr.cpu().numpy()
            fod[s:e] = o["f"].cpu().numpy()
            fiso[s:e] = o["f_iso"].cpu().numpy()
            s0[s:e] = o["s0"][:, 0].cpu().numpy()
    print(f"inference {n} voxels x {len(diff)} dirs in {time.time() - t0:.1f}s; "
          f"pred range [{pred.min():.3f}, {pred.max():.3f}]")

    # Voxels whose b0 and training-direction measurements are all exactly zero (outside the FOV/brain) are
    # predicted as zero, as any linear fit of those measurements would; a tiny positive value there would make
    # DTI of the data-consistent volume degenerate (FA = 1).
    zero = (subj.data[m][:, np.concatenate([subj.b0_idx, subj.train_idx])] == 0).all(1)
    pred[zero] = 0.0
    print(f"{int(zero.sum())} all-zero voxels set to 0")
    args.out.mkdir(parents=True, exist_ok=True)
    subj.mask = m   # slab runs: the prediction covers the slab only
    pc = cfg.get("pred_clip", -1)
    save_raw_prediction(subj, pred, args.out, clip=bool(cfg.get("clip", 1)) if pc < 0 else bool(pc))

    def save_map(arr, name):
        vol = np.zeros(m.shape + arr.shape[1:], np.float32)
        vol[m] = arr
        nib.save(nib.Nifti1Image(vol, subj.img.affine), str(args.out / name))

    save_map(fod, "fod_sh.nii.gz")
    save_map(fiso[:, 0] if model.n_iso == 1 else fiso, "fiso.nii.gz")
    save_map(s0, "s0.nii.gz")
    R = model.R().detach().cpu().numpy()
    (args.out / "fod_sh.json").write_text(json.dumps({
        "basis": f"dipy descoteaux07, legacy=False (real symmetric, orthonormal), sh_order_max={model.order}, "
                 f"{model.n_coef} coefs, gradient-table (bvec) frame",
        "convert_to_mrtrix": "dipy.reconst.shm.convert_sh_descoteaux_tournier (or sh_to_sf/sf_to_sh with tournier07)",
        "units": "fODF integral over the sphere = fiber attenuation fraction (kernel = 1 at b=0)",
        "response_R_l": {str(sh): R[i].tolist() for i, sh in enumerate(ck["shells"])},
        "response_evals_init": ck["response_evals"], "D_iso_q_units": model.log_diso.exp().detach().cpu().numpy().tolist(),
        "b_max": ck["b_max"]}, indent=2))
    write_json({"checkpoint": str(Path(ckpt_path).resolve()), "data_dir": str(args.data_dir.resolve()),
                "split_tag": tag, "n_train": len(subj.train_idx), "n_val": len(subj.val_idx),
                "n_test": len(subj.test_idx), "epoch": ck["epoch"], "cfg": cfg, "b0_scale": ck["b0_scale"],
                "n_pred_voxels": int(n), "frac_pred_outside_0_1": float(((pred < 0) | (pred > 1)).mean())},
               args.out / "predict_info.json")
    print(f"wrote {args.out}/predicted_full.nii.gz")


if __name__ == "__main__":
    main()
