"""SHOREPred (Sadegheih et al., MICCAI-W 2026; github.com/xmindflow/SHOREPred) as a supervised baseline, run as released.

Input  = data/<S>/input/<T>/dwi (b0 volumes + the setting's TRAIN directions; val directions are not used, as for the
         MSMT-CSD baseline). Each voxel is normalised by the mean of its own b0 volumes and fed with its 3x3x3
         neighbourhood, features [q_x, q_y, q_z, b/3010, S/S0] with q = sqrt(b/3010) * unit bvec, plus the synthetic
         b0 entry (q = 0, b = 0, S/S0 = 1) that the released preprocessing prepends (preprocess_raw_to_compact.py,
         dataset_mmap.py, utils.build_inputs). Only observed entries are passed: the network excludes masked entries
         from every step, so this equals their masked 271-entry input.
Output = 50 radial-order-6 SHORE coefficients (de-standardised with the released cohort stats), decoded with their
         shore_matrix_torch (DIPY legacy basis, zeta 700, HCP Delta/delta) at the full dir95 table
         (sp6 input + test volumes of data/<S>/input/sp6, raw order), times the voxel's mean b0
         -> runs/<S>/<T>/shorepred/predicted_full.nii.gz (95 volumes; score.py selects what each setting scores).
Usage: run_shorepred.py <S> <T> [--out DIR] [--batch N]
"""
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
SRC = Path(os.environ["THIRD_PARTY"]) / "SHOREPred"
sys.path.insert(0, str(SRC))
from models.deep_set_lite_strong import StrongLiteSpatialInvariantAttentionSet3D  # noqa: E402
from losses.shore_matrix_pytorch import shore_matrix_torch  # noqa: E402

MP = Path(os.environ["MP"])
CKPT = SRC / "weights/best_checkpoint_epoch_25_MSE_0.003667.pth"
STATS = SRC / "normalization_stats/whole_subject_list_shore_coeff_stats_rotation_aware_3x3x3.npz"
BVAL_MAX = 3010.0
EPS = 1e-6


def full_table(S):
    """Full dir95 gradient table in raw order = sp6 input volumes + sp6 test volumes (sp6 excludes nothing)."""
    d = MP / "data" / S / "input" / "sp6"
    ex = (d / "excluded_indices.txt").read_text().strip() if (d / "excluded_indices.txt").exists() else ""
    assert not ex, f"{S} sp6 excludes volumes {ex}: full table incomplete"
    parts = []
    for stem, idx in (("dwi", "input_indices"), ("test_dwi", "test_indices")):
        ii = [int(x) for x in (d / f"{idx}.txt").read_text().strip().split(",")]
        parts.append((ii, np.loadtxt(d / f"{stem}.bval"), np.loadtxt(d / f"{stem}.bvec").T))
    n = sum(len(ii) for ii, _, _ in parts)
    qb, qv = np.zeros(n), np.zeros((n, 3))
    for ii, b, v in parts:
        qb[ii], qv[ii] = b, v
    return qb, qv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("S")
    ap.add_argument("T")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=4096)
    a = ap.parse_args()
    out = a.out or MP / "runs" / a.S / a.T / "shorepred"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = MP / "data" / a.S / "input" / a.T
    img = nib.load(str(d / "dwi.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    bval = np.loadtxt(d / "dwi.bval")
    bvec = np.loadtxt(d / "dwi.bvec").T
    raw_in = [int(x) for x in (d / "input_indices.txt").read_text().strip().split(",")]
    train = {int(x) for x in (d / "train_indices.txt").read_text().strip().split(",")}
    b0 = bval < 50
    obs = np.array([k for k, r in enumerate(raw_in) if not b0[k] and r in train])
    assert len(obs) == len(train), (len(obs), len(train))

    s0 = np.maximum(data[..., b0].mean(-1), EPS)
    sig = data[..., obs] / s0[..., None]
    sig[data[..., b0].mean(-1) <= 0] = 0.0
    G = len(obs) + 1
    feats_q = np.zeros((G, 4), np.float32)
    u = bvec[obs] / np.maximum(np.linalg.norm(bvec[obs], axis=1, keepdims=True), 1e-8)
    bn = bval[obs] / BVAL_MAX
    feats_q[1:, :3] = np.sqrt(np.maximum(bn, 0))[:, None] * u
    feats_q[1:, 3] = bn
    vol = np.concatenate([np.ones(sig.shape[:3] + (1,), np.float32), sig], -1)       # (X, Y, Z, G)
    vol[data[..., b0].mean(-1) <= 0] = 0.0
    volp = np.pad(vol, ((1, 1), (1, 1), (1, 1), (0, 0)))

    R = MP.parent / "data_v14" / a.S / "ref"
    m = nib.load(str(d / "mask.nii.gz")).get_fdata() > 0      # the staged input mask, as for every other method
    vox = np.argwhere(m)

    qb, qv = full_table(a.S)
    qv = np.where(qb[:, None] > 50, qv / np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-8), 0.0)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StrongLiteSpatialInvariantAttentionSet3D(D=5, C=50, use_spatial_context=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"])
    model.to(dev).eval()
    st = np.load(STATS)
    mu = torch.tensor(st["shore_mu"], device=dev)
    sd = torch.tensor(st["shore_std"], device=dev)
    Phi = shore_matrix_torch(torch.tensor(qb, dtype=torch.float64), torch.tensor(qv, dtype=torch.float64)).float().to(dev)  # (95, 50)
    fq = torch.tensor(feats_q, device=dev)
    off = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    pred = np.zeros((len(vox), len(qb)), np.float32)
    volt = torch.tensor(volp, device=dev)
    with torch.inference_mode():
        for s in range(0, len(vox), a.batch):
            v = torch.tensor(vox[s:s + a.batch] + 1, device=dev)
            p = v[:, None, :] + torch.tensor(off, device=dev)[None]                     # (B, 27, 3)
            nb = volt[p[..., 0], p[..., 1], p[..., 2]].view(-1, 3, 3, 3, G, 1)          # (B, 3, 3, 3, G, 1)
            x = torch.cat([fq.view(1, 1, 1, 1, G, 4).expand(nb.shape[0], 3, 3, 3, G, 4), nb], -1)
            y = model(x) * sd + mu
            pred[s:s + a.batch] = (y @ Phi.T).cpu().numpy()
    full = np.zeros(m.shape + (len(qb),), np.float32)
    full[tuple(vox.T)] = pred * s0[tuple(vox.T)][:, None]
    nib.save(nib.Nifti1Image(full, img.affine, img.header), str(out / "predicted_full.nii.gz"))
    np.savetxt(out / "predicted_full.bval", qb[None], fmt="%g")
    np.savetxt(out / "predicted_full.bvec", qv.T, fmt="%.10f")
    info = {"method": "shorepred", "subject": a.S, "setting": a.T, "rc": 0, "gpu_wall_seconds": round(time.time() - t0, 1),
            "host": __import__("socket").gethostname(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "input": f"b0 ({int(b0.sum())}) + train ({len(obs)}) of data/{a.S}/input/{a.T}",
            "n_voxels": int(len(vox)), "attenuation_range": [float(pred.min()), float(pred.max())],
            "code": "github.com/xmindflow/SHOREPred @ " + (HERE / "COMMIT").read_text().strip(),
            "weights_md5": (HERE / "WEIGHTS_MD5").read_text().strip(), "torch": torch.__version__}
    (out / "runtime.json").write_text(json.dumps(info, indent=1))
    (out / "baseline_info.json").write_text(json.dumps({"method": "SHOREPred (released weights, no retraining)",
        "train_subjects_overlap_note": "SHOREPred train set includes hcp_sub111312 and hcp_sub125525; excluded from SHOREPred comparisons"}, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
