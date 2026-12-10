"""lobeinr_inr_diagnosis: byte copy of midl_paper/methods/r2b/code/train_tf.py (md5 120ecd67...) + swap flags toward
INR-MSMT-CSD (all defaults = the paper trainer unchanged):
  COORDS (axis | prop): prop = upstream create_input_space_prop (longest axis spans [-1, 1], same step on every axis).
  FF_INIT (gen | global): global = Fourier B drawn from the global torch RNG as randn(n, 3) * sigma (upstream).
  HEAD_INIT (small | default): default = PyTorch default init of the output layer (no std 1e-3 / bias init).
  NN_SPHERE (fib300 | rep724): rep724 = non-negativity on dipy repulsion724 (full sphere, upstream sphere).
  LAMBDA_NN_INR (0 | 1): 1 = INR's non-negativity weight in this run's data units: 4 pi (f_inr = sqrt(4 pi) f) in
    TARGET=raw, 4 pi / c in TARGET=att (c = data-weight ratio raw / att, printed as data_scale_c).
  CLIP_GRAD (1.0): gradient-norm clip, 0 = off.   TF32 (1 | 0).   DROP_LAST (0 | 1): drop the short last batch.
  TARGET (att | raw): raw = upstream units: targets = raw signal / per-shell p99 over the WHOLE training image (b0: mean
    b0 / p99 of the mean-b0 image), prediction = (c0_b0 / p99_s) x model signal (c0_b0 = WM response at b0), no per-voxel
    loss weights (NORM ignored).
  REG_KEEP (0 | 1): multiply LAMBDA_NN, LAMBDA_LAP, LAMBDA_DARD, LAMBDA_DSEP and CLIP_GRAD by c (keeps the paper
    regulariser / data balance when TARGET=raw changes the data-term scale).
  PRED_CLIP (-1 | 0 | 1): -1 = CLIP (paper); 1 = clip predicted attenuation to [0, 1] (upstream prediction).
  RAW_SCALE (shell | global): with TARGET=raw, shell = per-shell p99 (upstream); global = one scale for every shell and
    b0 (p99 of the mean-b0 image), i.e. raw units without per-shell weights.
  LOSS_SHELL (empty | lsn): learned shell noise, ported verbatim from lobeinr_sp24_retests/code/train_lsn/train_tf.py
    (md5 1b2d504b): one log sigma_s per diffusion shell, own Adam (LSN_LR 1e-2), initialised from the first batch's per-shell
    mean weighted squared residual, fitted by sum_s [log sigma_s + m_s / (2 sigma_s^2)] (m_s detached); network data term
    of shell s x w_s = sigma_s^-2 / mean_s(sigma^-2) (detached; step 0: w = 1). b0 term unchanged. Logged to lsn.jsonl.
  LOSS_SHELL=lsnfull: LSN extended to the mean-b0 target as a 4th group (b0, each shell): one learned log sigma_g per
    group (same NLL fit / init / Adam as lsn); network weights w_g = sigma_g^-2 x sum_h n_h m_h / sum_h n_h m_h sigma_h^-2
    (n_h = targets per voxel in the current loss: training directions of the shell, 6 for the b0 term; m_h = batch mean
    squared residual of the group, detached), i.e. renormalised every step so the weighted data loss equals the unweighted
    one: the data / prior balance stays the paper's; only the split between groups is learned (step 0: w = 1).
  RADIAL (mlp | empty) + RADIAL_LEARN / RADIAL_LR / RADIAL_H_PHI / RADIAL_H / RADIAL_DEVICE / RADIAL_CAP: the learned radial
    kernel, ported verbatim from ~/radial_kernel (commit 7ec5ec3; radial.py md5 3c7731c3, trainer hooks as in its
    code/radial/train_tf.py): R_l(b) one global function of b, pre-fitted to the table; needs LEARN_R=0.
  SLAB ("z0,z1"), EVAL_LAST (0 | 1): slab screen, as lobeinr_train_tricks (train only on voxels z0 <= z < z1; evaluate only
    after the last epoch, which does not change training).
speed: physics_runs train_tf.py + speed flags (all default off = physics_runs / R2b unchanged):
  DEC_GRAPH (0 | 1): run the Decomposer + ARD/SEP terms as a CUDA graph (torch.cuda.make_graphed_callables) on full
    DEC_VOX batches (eager on a shorter last batch). Same kernels and math as eager; removes per-op launch overhead.
  DEC_EVERY (1): lobe layer + lobe losses only on steps with step % DEC_EVERY == 0, lobe weights x DEC_EVERY there.
  DEC_START_EP (0): lobe layer from this 0-based epoch on (sets DEC_START = DEC_START_EP x steps per epoch).
  AMP_TRAIN (0 | 1): bf16 autocast for the trunk forward in training steps only (lobe layer and losses in fp32,
    evaluation in fp32). AMP (old flag) also autocasts evaluate.
  PROF_STEPS (0): time PROF_STEPS steps after PROF_SKIP (20) warm-up steps, with cuda sync between trunk forward,
    lobe forward, backward and optimizer; prints ms/step per segment, then the same steps unsynced, and exits.
physics_runs: track_first train_tf.py + two flags (both off = track_first unchanged; P1 needs no new flag, it sets
LAMBDA_NN / LAMBDA_LAP):
  SHELL_NORM (0 | 1, needs NORM=global): each diffusion shell's residual is in units of that shell's own p99 (raw train
    signal of the shell over mask_train voxels), as INR-MSMT-CSD's per-shell scale_data: shell weight (b0_v / p99_s)^2,
    divided by the same constant as NORM=global (mean over mask_full of (b0_v / p99_b0)^2). The b0 term is unchanged.
  LOSS=m2sq (needs NORM=global): per diffusion element k * (M_g^2 - (P_g^2 + M2_BIAS))^2 with M_g, P_g the measured and
    predicted signal in global units (attenuation x b0_v / p99_b0), M2_BIAS = 2 sigma_g^2. M2_BIAS (default auto) =
    mean M_g^2 over the b3000 training directions in CSF voxels (FA < CSF_FA and MD > CSF_MD from a DTI fit of b0 +
    b1000 training directions, inside mask_train), assumed equal for every shell. k = M2_K_SCALE / (4 mean_g2 c2), c2 =
    median M_g^2 over train voxels x training directions; M2_K_SCALE (1) is set from a measured gradient ratio so the
    data gradient on the fODF matches NORM=global MSE's.
    The b0 term stays MSE.
track_first: track_why train_ft.py + DEC_COMPILE (torch.compile the Decomposer, as plugin_full) + data-loss print.
quick_arch: idea2 train_dec.py + INIT_CKPT (warm start, non-strict) + ISO_SWAP (iso_table column order csf, gm).
lobe_slots idea 2 (copy of bridge/train_bridge.py = teacher A's trainer, final_run.sh): A trained with fixel-aware
losses. The output stays a free order-8 SH fODF; every training batch's fODF is decomposed into up to DEC_K lobes by
decomp.Decomposer (unrolled, differentiable), and lobe-level terms backpropagate into the SH:
  LAMBDA_DARD, DARD_EPS (0.05): ARD log penalty on the non-dominant lobe fractions (lobe_prior ard_loss form)
  LAMBDA_DSEP, DSEP_DEG (35): smaller lobe's fraction x closeness for lobe pairs within DSEP_DEG (lobe_prior sep_loss form)
  DEC_K (3), DEC_IT (10), DEC_REF (1), DEC_VOX (0 = all batch voxels, else the first DEC_VOX), DEC_START (step, 0)
All weights 0 = train_bridge.py unchanged.

Train Needlet v10 (v9 + MIN_EPOCHS: no checkpoint/early stop before it; VAL_EMA: EMA-smoothed val for both) (neural fODF field) on one subject.

Env (required): DATA_DIR, RUN_DIR.  Optional: NUM_TRAIN_DIRS / NUM_VAL_DIRS (checked against the split
files), SPLIT_TAG (v7), MASK (mask_full), EPOCHS (200), PATIENCE (25), BATCH (2048), ENC (hash|fourier),
HASH_LEVELS (16), HASH_FEAT (2), HASH_LOG2T (19), HASH_BASE (16), HASH_FINEST (0 = max volume dim),
FOURIER_N (128), FOURIER_SIGMA (8), USE_B0 (0), HIDDEN (256), LAYERS (3), ACT (silu), LR (2e-3),
LR_GRID (1e-2), RESPONSE (tensor|mrtrix|dhollander), SH_ORDER (8), N_ISO (1), LAMBDA_NN (1.0), LAMBDA_LAP (1e-6), LEARN_R (0 fixed | 1 per degree, bounded by R_LOG_MAX | 2 global scale per shell), R_LOG_MAX (0.5), USE_S0 (1), AMP (0), SEED (0).
v9: SPLIT_DIR (dir holding the split files; default DATA_DIR), KERNEL_L2_SCALE (1: radial diffusivity scale of the
tensor kernel, < 1 = sharper), ISO_DH (0 | 1: two isotropic compartments with FIXED per-shell attenuation from
dwi2response dhollander GM/CSF on b0 + train), B0_FIT (0 | 1: b0 volumes enter the data term), LAMBDA_SPARSE (0),
RICIAN (0 | 1: data term on the Rician expected magnitude, sigma from training-direction SH residuals),
RICIAN_SCALE (1), LAMBDA_TV (0: neighbour-difference penalty on fODF coefficients).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared/needlet_v14"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared/needlet_v14/bridge"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim.lr_scheduler import OneCycleLR  # noqa: E402

from data_v11 import (attenuation_full, b0_norm_padded, coords_of, estimate_response, frame_matrix, sigma_attenuation,  # noqa: E402
                     estimate_noise_sigma, estimate_noise_sigma_map, estimate_response_mrtrix, load_subject, shell_groups)
from model_v11 import NeuralFODF, response_zonal, rician_mean, rician_nll, sh_basis  # noqa: E402


def env(k, d, t=str):
    return t(os.environ.get(k, d))


def build_cfg(shape) -> dict:
    finest = env("HASH_FINEST", 0, int) or int(max(shape))
    return {
        "split_tag": env("SPLIT_TAG", "v7"), "mask": env("MASK", "mask_full"),
        "epochs": env("EPOCHS", 200, int), "patience": env("PATIENCE", 25, int), "batch": env("BATCH", 2048, int),
        "enc": env("ENC", "hash"),  # hash | fourier | raw (xyz only, ablation)
        "hash_levels": env("HASH_LEVELS", 16, int), "hash_feat": env("HASH_FEAT", 2, int),
        "hash_log2t": env("HASH_LOG2T", 19, int), "hash_base": env("HASH_BASE", 16, int), "hash_finest": finest,
        "fourier_n": env("FOURIER_N", 128, int), "fourier_sigma": env("FOURIER_SIGMA", 8.0, float),
        "use_b0": env("USE_B0", 0, int), "hidden": env("HIDDEN", 256, int), "layers": env("LAYERS", 3, int),
        "act": env("ACT", "silu"), "lr": env("LR", 2e-3, float), "lr_grid": env("LR_GRID", 1e-2, float),
        "lambda_nn": env("LAMBDA_NN", 1.0, float), "lambda_lap": env("LAMBDA_LAP", 1e-6, float),
        "learn_r": env("LEARN_R", 0, int), "r_log_max": env("R_LOG_MAX", 0.5, float), "use_s0": env("USE_S0", 1, int), "amp": env("AMP", 0, int),
        "seed": env("SEED", 0, int), "response": env("RESPONSE", "tensor"),
        "sh_order": env("SH_ORDER", 8, int), "n_iso": env("N_ISO", 1, int),
        "split_dir": env("SPLIT_DIR", ""), "kernel_l2_scale": env("KERNEL_L2_SCALE", 1.0, float),
        "iso_dh": env("ISO_DH", 0, int), "b0_fit": env("B0_FIT", 0, int), "lambda_sparse": env("LAMBDA_SPARSE", 0.0, float),
        "rician": env("RICIAN", 0, int), "rician_scale": env("RICIAN_SCALE", 1.0, float),
        "lambda_tv": env("LAMBDA_TV", 0.0, float),
        # v11: CLIP (0 = unclipped attenuation targets), LOSS (mse | nll = Rician NLL | m2 = sqrt(S^2 + 2 s^2) vs M),
        # NLL_WARM (epochs of MSE before switching to LOSS), SIGMA_FILE (raw-unit sigma map from b0 + train volumes),
        # fiber continuity (central difference along u at h voxels): CONT_REL (lambda relative to the data term,
        # calibrated on the first CONT_CAL steps) or LAMBDA_CONT2 (absolute), CONT_DIRS, CONT_VOX, CONT_H, CONT_NORM,
        # CONT_FRAME (affine | none | flipx | flipy | flipz).
        "clip": env("CLIP", 0, int), "loss": env("LOSS", "mse"), "nll_warm": env("NLL_WARM", 0, int),
        "sigma_file": env("SIGMA_FILE", ""), "cont_rel": env("CONT_REL", 0.0, float),
        "lambda_cont2": env("LAMBDA_CONT2", 0.0, float), "cont_cal": env("CONT_CAL", 20, int),
        "cont_dirs": env("CONT_DIRS", 64, int), "cont_vox": env("CONT_VOX", 256, int), "cont_h": env("CONT_H", 1.0, float),
        "cont_norm": env("CONT_NORM", 1, int), "cont_frame": env("CONT_FRAME", "affine"),
        "min_epochs": env("MIN_EPOCHS", 0, int), "val_ema": env("VAL_EMA", 0.0, float),
        "lambda_cont": env("LAMBDA_CONT", 0.0, float), "cont_k": env("CONT_K", 8, int), "cont_delta": env("CONT_DELTA", 1.0, float),
        "sigma_map": env("SIGMA_MAP", 0, int), "hetero": env("HETERO", 0, int),
        # bridge knobs (control -> MSMT-CSD_INR, one at a time): NORM (voxel | global), NN_MODE (v11 | inr),
        # SCHED (onecycle | inr = StepLR 0.99 per epoch), LOSSW (mean | inr), FF_LEARN, FF_NORAW, SHARE
        "norm": env("NORM", "voxel"), "nn_mode": env("NN_MODE", "v11"), "sched": env("SCHED", "onecycle"),
        "lossw": env("LOSSW", "mean"), "ff_learn": env("FF_LEARN", 0, int), "ff_noraw": env("FF_NORAW", 0, int),
        "share": env("SHARE", 0, int),
        "lambda_dard": env("LAMBDA_DARD", 0.0, float), "dard_eps": env("DARD_EPS", 0.05, float),
        "lambda_dsep": env("LAMBDA_DSEP", 0.0, float), "dsep_deg": env("DSEP_DEG", 35.0, float),
        "dec_k": env("DEC_K", 3, int), "dec_it": env("DEC_IT", 10, int), "dec_ref": env("DEC_REF", 1, int),
        "dec_vox": env("DEC_VOX", 0, int), "dec_start": env("DEC_START", 0, int),
        "dec_graph": env("DEC_GRAPH", 0, int), "dec_every": env("DEC_EVERY", 1, int),
        "dec_start_ep": env("DEC_START_EP", 0, int), "amp_train": env("AMP_TRAIN", 0, int),
        "coords": env("COORDS", "axis"), "ff_init": env("FF_INIT", "gen"), "head_init": env("HEAD_INIT", "small"),
        "nn_sphere": env("NN_SPHERE", "fib300"), "lambda_nn_inr": env("LAMBDA_NN_INR", 0, int),
        "clip_grad": env("CLIP_GRAD", 1.0, float), "tf32": env("TF32", 1, int), "drop_last": env("DROP_LAST", 0, int),
        "target": env("TARGET", "att"), "reg_keep": env("REG_KEEP", 0, int), "pred_clip": env("PRED_CLIP", -1, int),
    } | ({"radial": env("RADIAL", ""), "radial_learn": env("RADIAL_LEARN", 1, int), "radial_lr": env("RADIAL_LR", 0.0, float),
          "radial_h_phi": env("RADIAL_H_PHI", 16, int), "radial_h": env("RADIAL_H", 32, int),
          "radial_cap": env("RADIAL_CAP", 0.0, float),
          "radial_device": env("RADIAL_DEVICE", "cpu")} if os.environ.get("RADIAL") else {})


def coords_prop(vox: np.ndarray, shape) -> np.ndarray:
    """MSMT-CSD_INR datasets.create_input_space_prop at integer voxel indices."""
    s = np.array(shape, dtype=np.float64)
    return ((vox - (s - 1) / 2) * (2 / s.max())).astype(np.float32)


class GPUData:
    def __init__(self, subj, device, need_b0: bool, sigma_abs: float = 0.0, clip: bool = True, coords: str = "axis"):
        self.vox = np.argwhere(subj.mask_full)
        b0m = np.maximum(subj.b0_mean[subj.mask_full], 50.0)
        self.A_b0 = torch.from_numpy(np.clip(subj.data[subj.mask_full][:, subj.b0_idx] / b0m[:, None], 0, 2 if clip else np.inf)
                                     .astype(np.float32)).to(device)
        self.sig = torch.from_numpy((sigma_abs / b0m)[:, None].astype(np.float32)).to(device)
        self.step = torch.from_numpy((2.0 / np.array(subj.mask_full.shape, np.float32))).to(device)
        cf = coords_prop if coords == "prop" else coords_of
        self.coords = torch.from_numpy(cf(self.vox, subj.mask_full.shape)).to(device)
        self.vox_t = torch.from_numpy(self.vox).long().to(device)
        self.A = torch.from_numpy(attenuation_full(subj, clip)).to(device)
        self.train_vox = torch.from_numpy(np.where(subj.mask_train[subj.mask_full])[0]).to(device)
        b0pad, self.b0_scale = b0_norm_padded(subj, 2)
        self.b0pad = torch.from_numpy(b0pad).to(device) if need_b0 else None
        r = torch.arange(5, device=device)
        self.off = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)

    def patches(self, idx):
        if self.b0pad is None:
            return None
        p = self.vox_t[idx][:, None, :] + self.off[None]
        return self.b0pad[p[..., 0], p[..., 1], p[..., 2]].view(-1, 5, 5, 5)


def csf_mask(subj, groups, b0m: np.ndarray, fa_max: float, md_min: float) -> np.ndarray:
    """CSF voxels (mask_full order): log-linear DTI of the b1000 training directions vs the mean b0."""
    g = next(g for g in groups if g["shell"] == 1000)
    vols = subj.diff_idx[g["train"]]
    att = np.clip(subj.data[subj.mask_full][:, vols] / b0m[:, None], 1e-4, 1.0)
    u, b = subj.bvecs[vols], subj.bvals[vols]
    X = -b[:, None] * np.stack([u[:, 0] ** 2, u[:, 1] ** 2, u[:, 2] ** 2, 2 * u[:, 0] * u[:, 1], 2 * u[:, 0] * u[:, 2],
                                2 * u[:, 1] * u[:, 2]], 1)
    d = np.linalg.lstsq(X, np.log(att).T, rcond=None)[0].T
    D = np.stack([d[:, [0, 3, 4]], d[:, [3, 1, 5]], d[:, [4, 5, 2]]], 1)
    ev = np.linalg.eigvalsh(D)
    md = ev.mean(1)
    fa = np.sqrt(1.5 * ((ev - md[:, None]) ** 2).sum(1) / np.maximum((ev ** 2).sum(1), 1e-20))
    return (fa < fa_max) & (md > md_min)


@torch.no_grad()
def evaluate(model, gd, groups, Y, cfg, batch=32768) -> dict:
    """Pooled attenuation MSE / PSNR (pred clipped [0, 1]) over ALL mask_full voxels per split."""
    model.eval()
    se = {"train": 0.0, "val": 0.0, "test": 0.0}
    n = {"train": 0, "val": 0, "test": 0}
    N = gd.coords.shape[0]
    for s in range(0, N, batch):
        idx = torch.arange(s, min(N, s + batch), device=gd.coords.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
            o = model(gd.coords[idx], gd.patches(idx))
        for si, g in enumerate(groups):
            for split in se:
                cols = g[split + "_t"]
                if len(cols) == 0:
                    continue
                pred = model.signal(o, si, Y[cols])
                if gd.att_scale is not None:
                    pred = pred * gd.att_scale[idx]
                if cfg["rician"]:
                    pred = rician_mean(pred, gd.sig[idx], cfg['rician'])
                pred = pred.clamp(0, 1) if cfg["clip"] else pred.clamp_min(0)
                se[split] += float(((pred - gd.A[idx][:, cols]) ** 2).sum())
                n[split] += pred.numel()
    out = {}
    for k in se:
        if n[k]:
            mse = se[k] / n[k]
            out[k] = {"mse": mse, "psnr": 10 * math.log10(1.0 / mse)}
    model.train()
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = bool(env("TF32", 1, int))
    run_dir = Path(os.environ["RUN_DIR"])
    data_dir = Path(os.environ["DATA_DIR"])
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    t0 = time.time()
    split_tag = env("SPLIT_TAG", "v7")
    subj = load_subject(data_dir, split_tag, env("MASK", "mask_full"), env("SPLIT_DIR", "") or None)
    cfg = build_cfg(subj.mask_full.shape)
    import random
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    for k, n in (("NUM_TRAIN_DIRS", len(subj.train_idx)), ("NUM_VAL_DIRS", len(subj.val_idx))):
        if k in os.environ:
            assert int(os.environ[k]) == n, f"{k}={os.environ[k]} but split file has {n}"
    groups = shell_groups(subj)
    fold_k, fold_id = env("FOLD_K", 0, int), env("FOLD_ID", 0, int)
    if fold_k > 0:
        # angular cross-fitting member: drop fold FOLD_ID of each shell's training directions (per-shell random order,
        # round robin, seed FOLD_SEED) and use it as the selection set (val) -> checkpoint = lowest out-of-fold MSE
        rng = np.random.default_rng(env("FOLD_SEED", 0, int))
        for g in groups:
            fold = np.empty(len(g["train"]), int)
            fold[rng.permutation(len(g["train"]))] = np.arange(len(g["train"])) % fold_k
            g["val"], g["train"] = g["train"][fold == fold_id], g["train"][fold != fold_id]
        print(f"cross-fitting member {fold_id}/{fold_k}: train {[len(g['train']) for g in groups]} "
              f"held-out (selection) {[len(g['val']) for g in groups]} per shell")
    evals, ratio = estimate_response(subj)
    order = cfg["sh_order"]
    ev_k = evals.copy()
    ev_k[1:] = ev_k[1:] * cfg["kernel_l2_scale"]
    R_init = np.stack([response_zonal(ev_k, g["q"] * subj.b_max, order=order) for g in groups])
    iso_table = None
    if cfg["iso_dh"]:
        _, iso = estimate_response_mrtrix(subj, algo="dhollander", return_iso=True)
        cols = [iso["gm"][1:] / iso["gm"][0], iso["csf"][1:] / iso["csf"][0]]
        if env("ISO_SWAP", 0, int):  # warm start from a learned-D checkpoint: its compartment 0 is the fast (CSF-like) one
            cols = cols[::-1]
        iso_table = np.stack(cols, 1)
        assert iso_table.shape[0] == len(groups), f"iso rows {iso_table.shape} vs {len(groups)} shells"
        cfg["n_iso"] = 2
        print(f"dhollander iso attenuation (GM, CSF) per shell {np.round(iso_table, 4).tolist()}")
    sigma_abs = 0.0
    sigma_vol = None
    if cfg["sigma_map"] or cfg["hetero"]:
        sigma_vol = estimate_noise_sigma_map(subj) * cfg["rician_scale"]
        sv = sigma_vol[subj.mask_full]
        print(f"sigma map (raw units, training dirs): median {np.median(sv):.2f} p10 {np.percentile(sv, 10):.2f} p90 {np.percentile(sv, 90):.2f}")
        if cfg["rician"]:
            sigma_abs = np.maximum(sv, 1e-3)
    if cfg["rician"] and sigma_vol is None:
        sigma_abs = estimate_noise_sigma(subj) * cfg["rician_scale"]
        print(f"Rician data term: sigma {sigma_abs:.2f} (raw units, x{cfg['rician_scale']})")
    norm = np.sqrt(4 * np.pi / (2 * np.arange(0, 9, 2) + 1))

    def extend(R8: np.ndarray, Rt: np.ndarray) -> np.ndarray:
        """Degrees > 8 (MRtrix responses stop at 8): tensor kernel shape, matched to the l=8 term."""
        if order <= 8:
            return R8
        return np.concatenate([R8, Rt[5:] * (R8[4] / Rt[4] if Rt[4] != 0 else 0.0)])

    if cfg["response"] == "dhollander":
        # Per-shell WM kernels, absolutely normalised by the b0 row: fODF integral = WM signal fraction.
        rows = estimate_response_mrtrix(subj, algo="dhollander")
        assert len(rows) == len(groups) + 1, f"dhollander rows {len(rows)} != 1 + {len(groups)} shells"
        c0_b0 = rows[0, 0]
        R_dh = []
        for i in range(len(groups)):
            Ri = rows[i + 1] * norm * np.sqrt(4 * np.pi) / c0_b0
            n_ok = int(np.max(np.nonzero(Ri)[0])) + 1 if np.any(Ri) else 1
            if n_ok < 5:  # sparse shells: dwi2response lowers lmax; fill higher degrees with the tensor kernel shape
                t = R_init[i]
                Ri[n_ok:5] = t[n_ok:5] * (Ri[n_ok - 1] / t[n_ok - 1])
                print(f"shell {groups[i]['shell']}: dhollander lmax {2 * (n_ok - 1)}, l > {2 * (n_ok - 1)} from tensor kernel")
            R_dh.append(extend(Ri, R_init[i]))
        R_init = np.stack(R_dh)
        print(f"dhollander WM response rows {np.round(rows, 1).tolist()}")
    elif cfg["response"] == "mrtrix":
        # Shape (R_l / R_0) from MRtrix tournier, R_0 (mean single-fiber attenuation) from the tensor fit.
        assert len(groups) == 1, "RESPONSE=mrtrix is single-shell only"
        c = estimate_response_mrtrix(subj)
        R_mr = c * norm
        print(f"mrtrix tournier response c_l {np.round(c, 2).tolist()} -> R_l/R_0 {np.round(R_mr / R_mr[0], 4).tolist()}")
        R_init = extend(R_mr / R_mr[0] * R_init[0, 0], R_init[0])[None]
    print(f"split {split_tag}: train {len(subj.train_idx)} val {len(subj.val_idx)} test {len(subj.test_idx)}; "
          f"shells {[(g['shell'], round(g['q'], 4), len(g['train'])) for g in groups]}")
    print(f"response evals {evals} ratio {ratio:.3f}; R_init {np.round(R_init, 4).tolist()}")

    gd = GPUData(subj, device, bool(cfg["use_b0"]), sigma_abs, bool(cfg["clip"]), cfg["coords"])
    gd.att_scale = None
    slab = env("SLAB", "")
    if slab:   # quick screen (lobeinr_train_tricks): train only on voxels with z0 <= z < z1
        z0, z1 = map(int, slab.split(","))
        zt = gd.vox_t[gd.train_vox, 2]
        gd.train_vox = gd.train_vox[(zt >= z0) & (zt < z1)]
        cfg["slab"] = [z0, z1]
        print(f"SLAB z [{z0}, {z1}): {gd.train_vox.numel()} training voxels")
    gd.sig_att = None
    if cfg["loss"] in ("nll", "m2"):
        assert cfg["sigma_file"], "LOSS nll/m2 needs SIGMA_FILE"
        sa = sigma_attenuation(subj, cfg["sigma_file"])
        gd.sig_att = torch.from_numpy(sa[:, None]).to(device)
        st = sa[subj.mask_train[subj.mask_full]]
        # NLL ~ (M - A)^2 / (2 s^2) + const at high SNR: scaling by 2 median(s^2) keeps the regularizer balance of MSE.
        cfg["nll_scale"] = float(2 * np.median(st) ** 2)
        print(f"sigma_att (train voxels): median {np.median(st):.4f} p10 {np.percentile(st, 10):.4f} "
              f"p90 {np.percentile(st, 90):.4f}; nll_scale {cfg['nll_scale']:.2e}")
    # Per-shell sigma multipliers (SIGMA_SHELL_SCALE, comma list in shell order): the dof-corrected residual std of an
    # order-4 SH fit to the training directions exceeds the MP-PCA sigma (non-thermal direction-to-direction variance).
    sss = env("SIGMA_SHELL_SCALE", "")
    sig_scale = [float(x) for x in sss.split(",")] if sss else [1.0] * len(groups)
    cfg["sigma_shell_scale"] = sig_scale
    assert len(sig_scale) == len(groups)
    Fm = torch.from_numpy(frame_matrix(subj.img.affine)).to(device)
    fr = cfg["cont_frame"]
    if fr != "affine":
        Fm = torch.eye(3, device=device)
        if fr.startswith("flip"):
            Fm["xyz".index(fr[-1]), "xyz".index(fr[-1])] = -1
    print(f"continuity frame ({fr}): {Fm.cpu().numpy().round(3).tolist()}")
    cont_lambda = cfg["lambda_cont2"]
    cont_on = cfg["cont_rel"] > 0 or cont_lambda > 0 or bool(env("CONT_MEASURE", 0, int))
    cal = {"mse": [], "cont": []}

    def data_term(pr, M, sig, ep):
        """Per-element data loss (unscaled sum is taken by the caller)."""
        if cfg["loss"] == "mse" or ep < cfg["nll_warm"]:
            return (pr - M) ** 2
        if cfg["loss"] == "m2":
            return (torch.sqrt(pr.clamp_min(0) ** 2 + 2 * sig ** 2 + 1e-12) - M) ** 2
        return cfg["nll_scale"] * rician_nll(M, F.softplus(pr, beta=100.0), sig)

    def continuity(f_batch, coords_batch):
        """mean over voxels x and K random hemisphere directions u of f+(x,u) [(f(x+hu,u) - f(x-hu,u)) / 2h]^2."""
        Vc = min(cfg["cont_vox"], f_batch.shape[0])
        pick = torch.randperm(model.B_nn.shape[0], device=device)[:cfg["cont_dirs"]]
        Bk = model.B_nn[pick]                                        # (K, C)
        dx = (model.nn_dirs[pick] @ Fm.T) * cfg["cont_h"] * gd.step   # (K, 3) normalized-coordinate offset
        x0 = coords_batch[:Vc, None, :]
        K = Bk.shape[0]
        fp = model(((x0 + dx).reshape(-1, 3)), None)["f"].view(Vc, K, -1)
        fm = model(((x0 - dx).reshape(-1, 3)), None)["f"].view(Vc, K, -1)
        d = ((fp * Bk).sum(-1) - (fm * Bk).sum(-1)) / (2 * cfg["cont_h"])
        w = F.relu(f_batch[:Vc] @ Bk.T).detach()                     # (Vc, K)
        if cfg["cont_norm"]:
            mloc = w.mean(1, keepdim=True) + 1e-4
            w, d = w / mloc, d / mloc
        return (w * d ** 2).sum() / (w.sum() + 1e-8)
    if cfg["hetero"]:
        b0m = np.maximum(subj.b0_mean[subj.mask_full], 50.0)
        sa = np.maximum(sigma_vol[subj.mask_full], np.percentile(sigma_vol[subj.mask_full], 5)) / b0m
        w = 1.0 / sa ** 2
        w = np.clip(w / np.median(w), 0.1, 10.0)
        gd.w = torch.from_numpy((w / w.mean())[:, None].astype(np.float32)).to(device)
        print(f"heteroscedastic weights 1/sigma_att^2: p10 {np.percentile(w, 10):.2f} p90 {np.percentile(w, 90):.2f}")
    else:
        gd.w = None
    if cfg["norm"] == "global":
        # INR scales the signal globally (per-shell p99) instead of dividing by each voxel's b0, so voxel v's residual in
        # those units is its attenuation residual x b0_v / scale: weight (b0_v / p99 b0)^2, normalised to mean 1.
        b0m = np.maximum(subj.b0_mean[subj.mask_full], 50.0)
        w = (b0m / np.percentile(b0m[subj.mask_train[subj.mask_full]], 99)) ** 2
        gd.w = torch.from_numpy((w / w.mean())[:, None].astype(np.float32)).to(device)
        print(f"global-scaling weights (b0 / p99)^2: p10 {np.percentile(w / w.mean(), 10):.2f} p90 {np.percentile(w / w.mean(), 90):.2f}")
    shell_norm = bool(env("SHELL_NORM", 0, int))
    cfg["shell_norm"] = int(shell_norm)
    if shell_norm or cfg["loss"] == "m2sq":
        assert cfg["norm"] == "global", "SHELL_NORM / LOSS=m2sq need NORM=global"
        trm = subj.mask_train[subj.mask_full]
        p99_b0 = float(np.percentile(b0m[trm], 99))
        mean_g2 = float(((b0m / p99_b0) ** 2).mean())
    if shell_norm:
        raw = subj.data[subj.mask_full]
        p99_s = [float(np.percentile(raw[trm][:, subj.diff_idx[g["train"]]], 99)) for g in groups]
        gd.w_shell = [torch.from_numpy(((b0m / p) ** 2 / mean_g2)[:, None].astype(np.float32)).to(device) for p in p99_s]
        cfg["p99_b0"], cfg["p99_shell"] = p99_b0, p99_s
        print(f"SHELL_NORM: p99 b0 {p99_b0:.1f}, shells {[round(p, 1) for p in p99_s]} -> shell weight vs NORM=global "
              f"(p99_b0 / p99_s)^2 {[round((p99_b0 / p) ** 2, 3) for p in p99_s]}")
    if cfg["loss"] == "m2sq":
        gd.gscale = torch.from_numpy((b0m / p99_b0)[:, None].astype(np.float32)).to(device)
        Ag = gd.A.cpu().numpy() * (b0m / p99_b0)[:, None]
        sh = [g["shell"] for g in groups]
        tr_cols = np.concatenate([g["train"] for g in groups])
        c2 = float(np.median(Ag[trm][:, tr_cols] ** 2))
        bias = env("M2_BIAS", "auto")
        if bias == "auto":
            csf = csf_mask(subj, groups, b0m, env("CSF_FA", 0.1, float), env("CSF_MD", 2.5e-3, float)) & trm
            m2 = Ag[csf][:, groups[sh.index(3000)]["train"]] ** 2
            bias = float(m2.mean())
            for g in groups:
                q = Ag[csf][:, g["train"]] ** 2
                print(f"CSF M_g^2 shell {g['shell']}: mean {q.mean():.3e} median {np.median(q):.3e} (median/ln2 {np.median(q) / math.log(2):.3e})")
            cfg["csf_vox"] = int(csf.sum())
            print(f"m2sq: CSF voxels {int(csf.sum())}; 2 sigma_g^2 = mean M_g^2 at b3000 = {bias:.3e} (sigma_g {math.sqrt(bias / 2):.4f}, "
                  f"raw sigma ~ {math.sqrt(bias / 2) * p99_b0:.1f})")
        cfg["m2_bias"], cfg["m2_c2"] = float(bias), c2
        # M2_K_SCALE: measured correction so the data gradient matches NORM=global MSE (calib.sh, R2b checkpoint)
        cfg["m2_k"] = env("M2_K_SCALE", 1.0, float) / (4 * mean_g2 * c2)
        print(f"m2sq: c2 (median M_g^2) {c2:.3e}, mean_g2 {mean_g2:.3f}, k {cfg['m2_k']:.3e}, bias {cfg['m2_bias']:.3e}")
    # ---- diagnosis: upstream data units (per-shell p99 over the whole training image) and the data-scale ratio c
    b0m_d = np.maximum(subj.b0_mean[subj.mask_full], 50.0)
    p99_s_img = [float(np.percentile(subj.data[..., subj.diff_idx[g["train"]]], 99)) for g in groups]
    p99_b0_img = float(np.percentile(subj.data[..., subj.b0_idx].mean(-1), 99))
    n_ps = sum(len(g["train"]) for g in groups) / len(groups)
    w_att = (b0m_d / np.percentile(b0m_d[subj.mask_train[subj.mask_full]], 99)) ** 2
    w_att = w_att / w_att.mean() if cfg["norm"] == "global" else np.ones_like(w_att)
    trv = subj.mask_train[subj.mask_full]
    if env("RAW_SCALE", "shell") == "global":   # one scale (p99 mean b0) for every shell
        p99_s_img = [p99_b0_img] * len(groups)
    cfg["raw_scale"] = env("RAW_SCALE", "shell")
    num = sum(len(g["train"]) * ((b0m_d[trv] / p) ** 2).mean() for g, p in zip(groups, p99_s_img)) + n_ps * ((b0m_d[trv] / p99_b0_img) ** 2).mean()
    den = (sum(len(g["train"]) for g in groups) + n_ps) * w_att[trv].mean()
    c_scale = float(num / den)
    cfg["data_scale_c"], cfg["p99_shell_img"], cfg["p99_b0_img"] = c_scale, p99_s_img, p99_b0_img
    print(f"DIAG data_scale_c (raw-unit / att-unit data weight) {c_scale:.4f}; p99 shells (whole image) "
          f"{[round(p, 1) for p in p99_s_img]}, p99 mean b0 {p99_b0_img:.1f}")
    raw = cfg["target"] == "raw"
    if raw:
        assert cfg["response"] == "dhollander", "TARGET=raw needs RESPONSE=dhollander (c0_b0)"
        c0_b0 = float(estimate_response_mrtrix(subj, algo="dhollander")[0, 0])
        cfg["c0_b0"] = c0_b0
        kcol = np.zeros(len(subj.diff_idx), np.float32)
        for g, p in zip(groups, p99_s_img):
            kcol[g["all"]] = p
        gd.T = torch.from_numpy((subj.data[subj.mask_full][:, subj.diff_idx] / kcol[None]).astype(np.float32)).to(device)
        gd.T_b0 = torch.from_numpy((subj.b0_mean[subj.mask_full] / p99_b0_img)[:, None].astype(np.float32)).to(device)
        gd.k_s = [c0_b0 / p for p in p99_s_img]
        gd.k_0 = c0_b0 / p99_b0_img
        gd.att_scale = torch.from_numpy((c0_b0 / b0m_d)[:, None].astype(np.float32)).to(device)
        gd.w = None
        print(f"DIAG TARGET=raw: c0_b0 {c0_b0:.1f}, k_s {[round(k, 4) for k in gd.k_s]}, k_0 {gd.k_0:.4f}")
    if cfg["reg_keep"]:
        for k in ("lambda_nn", "lambda_lap", "lambda_dard", "lambda_dsep", "clip_grad"):
            cfg[k] = cfg[k] * c_scale
        print(f"DIAG REG_KEEP: lambda_nn {cfg['lambda_nn']:.4g} lambda_lap {cfg['lambda_lap']:.4g} lambda_dard "
              f"{cfg['lambda_dard']:.4g} lambda_dsep {cfg['lambda_dsep']:.4g} clip_grad {cfg['clip_grad']:.4g}")
    if cfg["lambda_nn_inr"]:
        cfg["lambda_nn"] = 4 * math.pi * (1.0 if raw else 1.0 / c_scale)
        print(f"DIAG LAMBDA_NN_INR: lambda_nn {cfg['lambda_nn']:.4g}")
    lsn_full = env("LOSS_SHELL", "") == "lsnfull"
    lsn_on = env("LOSS_SHELL", "") == "lsn" or lsn_full
    cfg["loss_shell"] = env("LOSS_SHELL", "") if lsn_on else ""
    if lsn_on:
        assert not shell_norm and cfg["loss"] == "mse" and not cfg["rician"], "LOSS_SHELL=lsn: plain MSE data term only"
        lsn_logsig, lsn_opt, lsn_hist = None, None, []
        lsn_w = torch.ones(len(groups) + (1 if lsn_full else 0), device=device)
        lsn_n = torch.tensor([float(len(g["train"])) for g in groups] + ([sum(len(g["train"]) for g in groups) / len(groups)] if lsn_full else []), device=device)
        (run_dir / "lsn.jsonl").write_text("")
    Y = torch.from_numpy(sh_basis(subj.bvecs[subj.diff_idx], cfg["sh_order"])[0]).to(device)
    for g in groups:
        for k in ("train", "val", "test"):
            g[k + "_t"] = torch.from_numpy(g[k]).to(device)
    print(f"voxels: full {gd.coords.shape[0]}, train {gd.train_vox.numel()}; b0_scale {gd.b0_scale:.1f}; "
          f"load {time.time() - t0:.0f}s")

    model = NeuralFODF(cfg, R_init, [g["q"] for g in groups], subj.b_max, iso_table).to(device)
    init_ckpt = env("INIT_CKPT", "")
    if init_ckpt:
        sd = torch.load(init_ckpt, map_location=device, weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if k != "iso_table"}
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"INIT_CKPT {init_ckpt}: missing {miss} unexpected {unexp}")
        cfg["init_ckpt"] = init_ckpt
    radial_on = bool(cfg.get("radial"))
    rad_ids, rad_ref = set(), None
    if radial_on:
        assert cfg["radial"] == "mlp", f"RADIAL={cfg['radial']} (only mlp)"
        assert cfg["learn_r"] == 0, "RADIAL replaces LEARN_R: set LEARN_R=0"
        from radial import attach_radial
        tr = time.time()
        b_sh = [g["q"] * subj.b_max for g in groups]
        info = attach_radial(model, b_sh, R_init, bool(cfg["radial_learn"]), cfg["radial_h_phi"], cfg["radial_h"], cfg["seed"],
                             cfg["radial_device"])
        cfg["radial_fit"] = {k: info[k] for k in ("max_rel_err_shells", "float32_equal", "float32_total", "prior",
                                                    "prefit_loss", "prior_rms_phi", "prior_rms_m") if k in info}
        cfg["radial_fit"]["sz_params"] = {k: float(v) for k, v in (info.get("sz_params") or {}).items()}
        cfg["radial_fit"]["b_shells"] = b_sh
        print(f"RADIAL mlp: pre-fit to the table at b {np.round(b_sh, 1).tolist()} in {time.time() - tr:.1f}s: max rel err "
              f"{info['max_rel_err_shells']:.2e}, float32-equal {info['float32_equal']}/{info['float32_total']}; prior "
              f"{info['prior']} { {k: round(float(v), 4) for k, v in (info.get('sz_params') or {}).items()} } (rms rel R0 {info.get('sz_rms_rel_R0', float('nan')):.3e}); "
              f"learn {cfg['radial_learn']} lr {cfg['radial_lr'] or cfg['lr']} cap {cfg['radial_cap']}")
        rad_ids = {id(p) for p in model.radial.parameters()}
        rad_ref = [p.detach().clone() for p in model.radial.parameters()]
    grid_params = list(model.enc.parameters()) if cfg["enc"] == "hash" else []
    gid = {id(p) for p in grid_params}
    other = [p for p in model.parameters() if id(p) not in gid and p.requires_grad and id(p) not in rad_ids]
    pg = [{"params": other, "lr": cfg["lr"]}]
    max_lr = [cfg["lr"]]
    if grid_params:
        pg.append({"params": grid_params, "lr": cfg["lr_grid"], "eps": 1e-15})
        max_lr.append(cfg["lr_grid"])
    if radial_on and cfg["radial_learn"]:
        pg.append({"params": list(model.radial.parameters()), "lr": cfg["radial_lr"] or cfg["lr"]})
        max_lr.append(cfg["radial_lr"] or cfg["lr"])
    opt = torch.optim.Adam(pg)
    steps_per_epoch = (gd.train_vox.numel() // cfg["batch"]) if cfg["drop_last"] else math.ceil(gd.train_vox.numel() / cfg["batch"])
    if cfg["sched"] == "inr":
        sched = None
        sched_ep = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.99)
    else:
        sched_ep = None
        sched = OneCycleLR(opt, max_lr=max_lr, total_steps=cfg["epochs"] * steps_per_epoch, pct_start=0.1,
                           anneal_strategy="cos", div_factor=10, final_div_factor=100)
    print(f"params {sum(p.numel() for p in model.parameters()):,}; cfg {json.dumps(cfg)}")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    n_train_dirs = sum(len(g["train"]) for g in groups) + (len(subj.b0_idx) if cfg["b0_fit"] else 0)
    dec_on = cfg["lambda_dard"] > 0 or cfg["lambda_dsep"] > 0
    if dec_on:
        from decomp import Decomposer, ard_term, sep_term
        dec = Decomposer(cfg["dec_k"], cfg["dec_it"], cfg["dec_ref"], cfg.get("kappa_min", 1.0), cfg.get("kappa_max", 200.0)).to(device)
    dec_fn = torch.compile(dec) if dec_on and env("DEC_COMPILE", 0, int) else (dec if dec_on else None)
    if cfg["dec_start_ep"] > 0:
        cfg["dec_start"] = cfg["dec_start_ep"] * steps_per_epoch
        print(f"DEC_START_EP {cfg['dec_start_ep']}: lobe layer from step {cfg['dec_start']}")

    def dec_eager(fv):
        dd = dec_fn(fv)
        return ard_term(dd, cfg["dard_eps"]), sep_term(dd, cfg["dsep_deg"]), dd["w"].detach()

    dec_graphed = None
    if dec_on and cfg["dec_graph"]:
        assert cfg["dec_vox"] > 0, "DEC_GRAPH needs a fixed DEC_VOX"

        class _DecLoss(torch.nn.Module):
            def forward(self, fv):
                dd = dec(fv)
                return ard_term(dd, cfg["dard_eps"]), sep_term(dd, cfg["dsep_deg"]), dd["w"].detach()

        gen = torch.Generator(device=device).manual_seed(12345)  # own generator: the default CUDA RNG (batch order) is untouched
        sample = torch.randn(cfg["dec_vox"], model.n_coef, device=device, generator=gen) * 0.1
        sample[:, 0] += 0.3
        dec_graphed = torch.cuda.make_graphed_callables(_DecLoss(), (sample.requires_grad_(True),))
        print(f"DEC_GRAPH: decomposer + lobe losses captured as a CUDA graph for {cfg['dec_vox']} voxels")
    prof_n, prof_skip = env("PROF_STEPS", 0, int), env("PROF_SKIP", 20, int)
    prof = {"trunk_fwd": 0.0, "dec_fwd": 0.0, "backward": 0.0, "opt": 0.0, "total": 0.0}

    def sync_t():
        if prof_n:
            torch.cuda.synchronize()
        return time.time()
    n_dec_steps = 0
    n_cap_proj = 0
    if radial_on:
        (run_dir / "radial.jsonl").write_text("")
        b_curve = torch.tensor([0.0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000], dtype=torch.float64)
    step = 0
    calib_g = []
    best, best_ep, bad = float("inf"), -1, 0
    hist = []
    for ep in range(cfg["epochs"]):
        te = time.time()
        perm = gd.train_vox[torch.randperm(gd.train_vox.numel(), device=device)]
        acc = np.zeros(3)
        acc_c = 0.0
        acc_d = np.zeros(4)
        acc_l = 0.0
        n_use = perm.numel() - (perm.numel() % cfg["batch"] if cfg["drop_last"] else 0)
        for s in range(0, n_use, cfg["batch"]):
            idx = perm[s:s + cfg["batch"]]
            if prof_n and step == prof_skip:
                prof = dict.fromkeys(prof, 0.0)
            if prof_n and step == prof_skip + prof_n:
                print("PROF ms/step over %d steps (synced): " % prof_n + " ".join(f"{k} {v / prof_n * 1e3:.1f}" for k, v in prof.items()), flush=True)
                torch.cuda.synchronize()
                tu = time.time()
            if prof_n and step == prof_skip + 2 * prof_n:
                torch.cuda.synchronize()
                print(f"PROF unsynced ms/step over {prof_n} steps: {(time.time() - tu) / prof_n * 1e3:.1f} "
                      f"(steps/epoch {steps_per_epoch})", flush=True)
                sys.exit(0)
            t_a = sync_t()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"] or cfg["amp_train"])):
                o = model(gd.coords[idx], gd.patches(idx))
            A = gd.A[idx]
            sq = 0.0
            sq_mse = 0.0
            lsn_m = [] if lsn_on else None
            sg = gd.sig[idx]
            sga = gd.sig_att[idx] if gd.sig_att is not None else None
            for si, g in enumerate(groups):
                c = g["train_t"]
                pr = model.signal(o, si, Y[c])
                if raw:
                    r2 = (pr * gd.k_s[si] - gd.T[idx][:, c]) ** 2
                    sq_mse = sq_mse + r2.detach().sum()
                    if lsn_on:
                        lsn_m.append(r2.detach().float().mean())
                        sq = sq + lsn_w[si] * r2.sum()
                        continue
                    sq = sq + r2.sum()
                    continue
                if cfg["rician"]:
                    pr = rician_mean(pr, sg, cfg['rician'])
                sq_mse = sq_mse + ((pr - A[:, c]) ** 2).detach().sum()
                if cfg["loss"] == "m2sq":
                    gv = gd.gscale[idx]
                    sq = sq + (cfg["m2_k"] * ((A[:, c] * gv) ** 2 - (pr * gv) ** 2 - cfg["m2_bias"]) ** 2).sum()
                    continue
                r2 = data_term(pr, A[:, c], None if sga is None else sga * sig_scale[si], ep)
                if shell_norm:
                    sq = sq + (r2 * gd.w_shell[si][idx]).sum()
                    continue
                if lsn_on:
                    rw = r2 * gd.w[idx] if gd.w is not None else r2
                    lsn_m.append(rw.detach().float().mean())
                    sq = sq + lsn_w[si] * rw.sum()
                    continue
                sq = sq + (r2 * gd.w[idx] if gd.w is not None else r2).sum()
            wb = gd.w[idx] if gd.w is not None else 1.0
            if raw:
                assert cfg["b0_fit"] and cfg["lossw"] == "inr", "TARGET=raw implements the upstream loss only"
                pr = model.signal_b0(o) * gd.k_0
                n_per_shell = sum(len(g["train"]) for g in groups) / len(groups)
                if lsn_full:
                    e0 = (pr - gd.T_b0[idx]) ** 2
                    lsn_m.append(e0.detach().float().mean())
                    sq = sq + lsn_w[-1] * (n_per_shell * e0).sum()
                else:
                    sq = sq + (n_per_shell * (pr - gd.T_b0[idx]) ** 2).sum()
            elif cfg["b0_fit"] and cfg["lossw"] == "inr":
                # INR: the MEAN b0 is one target, weighted by the number of directions per shell
                pr = model.signal_b0(o)
                n_per_shell = sum(len(g["train"]) for g in groups) / len(groups)
                if lsn_full:
                    e0 = (pr - gd.A_b0[idx].mean(-1, keepdim=True)) ** 2 * wb
                    lsn_m.append(e0.detach().float().mean())
                    sq = sq + lsn_w[-1] * (n_per_shell * e0).sum()
                else:
                    sq = sq + (n_per_shell * (pr - gd.A_b0[idx].mean(-1, keepdim=True)) ** 2 * wb).sum()
            elif cfg["b0_fit"]:
                pr = model.signal_b0(o)
                if cfg["rician"]:
                    pr = rician_mean(pr, sg, cfg['rician'])
                sq = sq + (((pr - gd.A_b0[idx]) ** 2) * wb).sum()
            # INR sums the squared residuals over directions (mean over voxels); ours averages over directions too
            mse = sq / idx.numel() if cfg["lossw"] == "inr" else sq / (idx.numel() * n_train_dirs)
            mse_plain = sq_mse / (idx.numel() * n_train_dirs)
            l_nn = model.nonneg_penalty(o["f"])
            l_lap = model.lap_penalty(o["f"])
            loss = mse + cfg["lambda_nn"] * l_nn + cfg["lambda_lap"] * l_lap
            if env("CALIB_GRAD", 0, int):  # data-term gradient wrt the fODF SH of the decomposed voxels (lobe-weight calibration)
                gf = torch.autograd.grad(mse, o["f"], retain_graph=True)[0][:1024]
                calib_g.append(float(gf.norm(dim=-1).mean()))
                if len(calib_g) >= env("CALIB_STEPS", 100, int):
                    print(f"CALIB_GRAD mean |d data / d f| over {len(calib_g)} steps (first 1024 vox): {np.mean(calib_g):.6e} median {np.median(calib_g):.6e} data {mse.item():.6f}", flush=True)
                    sys.exit(0)
            t_b = sync_t()
            if dec_on and step >= cfg["dec_start"] and step % cfg["dec_every"] == 0:
                fv = o["f"][:cfg["dec_vox"]] if cfg["dec_vox"] > 0 else o["f"]
                fv = fv.float()
                if dec_graphed is not None and fv.shape[0] == cfg["dec_vox"]:
                    t_ard, t_sep, w_d = dec_graphed(fv)
                else:
                    t_ard, t_sep, w_d = dec_eager(fv)
                if cfg["dec_every"] == 1:  # R2b's expression (same rounding)
                    loss = loss + cfg["lambda_dard"] * t_ard + cfg["lambda_dsep"] * t_sep
                else:
                    loss = loss + cfg["dec_every"] * (cfg["lambda_dard"] * t_ard + cfg["lambda_dsep"] * t_sep)
                n_dec_steps += 1
                with torch.no_grad():
                    fr = w_d / w_d.sum(-1, keepdim=True).clamp_min(1e-6)
                    acc_d += [t_ard.item(), t_sep.item(), float((fr > 0.1).sum(-1).float().mean()),
                              float(fr.sort(-1, descending=True).values[:, 1:].sum(-1).mean())]
            if cfg["lambda_sparse"] > 0:
                loss = loss + cfg["lambda_sparse"] * model.sparsity_penalty(o["f"])
            if cfg["lambda_cont"] > 0:
                # Fiber continuity: along-fiber finite difference of the fODF amplitude, weighted by the lobe amplitude.
                V, K = idx.numel(), cfg["cont_k"]
                pick = torch.randint(0, model.B_nn.shape[0], (V, K), device=device)
                Bk = model.B_nn[pick]                                   # (V, K, n_coef)
                u = model.nn_dirs[pick]                                 # (V, K, 3) unit, gradient (voxel) frame
                sgn = torch.randint(0, 2, (V, K, 1), device=device).float() * 2 - 1
                dx = (sgn * u * cfg["cont_delta"]) * gd.step            # normalized-coordinate offset of delta voxels
                xs = (gd.coords[idx][:, None, :] + dx).reshape(-1, 3)
                o3 = model(xs, None)
                a0 = model.amp_at(o["f"], Bk)
                a1 = (o3["f"].view(V, K, -1) * Bk).sum(-1)
                wpos = F.relu(a0).detach()
                l_cont = (wpos * (a1 - a0) ** 2).sum() / (wpos.sum() + 1e-8) / cfg["cont_delta"] ** 2
                loss = loss + cfg["lambda_cont"] * l_cont
            if cont_on:
                with torch.set_grad_enabled(cont_lambda > 0 or cfg["cont_rel"] > 0):
                    l_c = continuity(o["f"], gd.coords[idx])
                if cfg["cont_rel"] > 0 and len(cal["cont"]) < cfg["cont_cal"]:
                    cal["mse"].append(mse_plain.item())
                    cal["cont"].append(l_c.item())
                    if len(cal["cont"]) == cfg["cont_cal"]:
                        cont_lambda = cfg["cont_rel"] * float(np.mean(cal["mse"]) / max(np.mean(cal["cont"]), 1e-12))
                        cfg["lambda_cont_calibrated"] = cont_lambda
                        print(f"continuity: mse {np.mean(cal['mse']):.3e} L_cont {np.mean(cal['cont']):.3e} -> "
                              f"lambda {cont_lambda:.3e} (rel {cfg['cont_rel']})")
                elif cont_lambda > 0:
                    loss = loss + cont_lambda * l_c
                acc_c += l_c.item()
            if cfg["lambda_tv"] > 0:
                ax = torch.randint(0, 3, (idx.numel(),), device=device)
                sgn = torch.randint(0, 2, (idx.numel(),), device=device).float() * 2 - 1
                d = torch.zeros(idx.numel(), 3, device=device)
                d[torch.arange(idx.numel(), device=device), ax] = sgn * gd.step[ax]
                o2 = model(gd.coords[idx] + d, None)
                loss = loss + cfg["lambda_tv"] * torch.sqrt(((o["f"] - o2["f"]) ** 2).sum(-1) + 1e-8).mean()
            t_c = sync_t()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            t_d = sync_t()
            if cfg["clip_grad"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
            opt.step()
            if radial_on and cfg["radial_learn"] and cfg["radial_cap"] > 0:
                if model.radial.project_cap(cfg["radial_cap"], rad_ref) < 1.0:
                    n_cap_proj += 1
            if lsn_on:
                m_s = torch.stack(lsn_m).clamp_min(1e-12)
                if lsn_logsig is None:
                    lsn_logsig = torch.nn.Parameter(0.5 * torch.log(m_s))
                    lsn_opt = torch.optim.Adam([lsn_logsig], lr=env("LSN_LR", 1e-2, float))
                    print(f"LSN init sigma_s (first-batch RMS weighted residual): {lsn_logsig.exp().tolist()}", flush=True)
                l_sig = (lsn_logsig + m_s / (2 * torch.exp(2 * lsn_logsig))).sum()
                lsn_opt.zero_grad(set_to_none=True)
                l_sig.backward()
                lsn_opt.step()
                with torch.no_grad():
                    wi = torch.exp(-2 * lsn_logsig)
                    if lsn_full:   # keep the weighted data loss equal to the unweighted one (balance with the priors)
                        lsn_w = (wi * (lsn_n * m_s).sum() / (lsn_n * m_s * wi).sum()).detach()
                    else:
                        lsn_w = (wi / wi.mean()).detach()
            if sched is not None:
                sched.step()
            if prof_n:
                t_e = sync_t()
                for k, v in (("trunk_fwd", t_b - t_a), ("dec_fwd", t_c - t_b), ("backward", t_d - t_c), ("opt", t_e - t_d), ("total", t_e - t_a)):
                    prof[k] += v
            step += 1
            acc += [mse_plain.item(), l_nn.item(), l_lap.item()]
            acc_l += mse.item()
        if sched_ep is not None:
            sched_ep.step()
        nb = math.ceil(perm.numel() / cfg["batch"])
        if env("EVAL_LAST", 0, int) and ep + 1 < cfg["epochs"]:
            ev = {"train": {"mse": float("nan"), "psnr": float("nan")}}
        else:
            ev = evaluate(model, gd, groups, Y, cfg)
        val_raw = ev["val"]["mse"] if "val" in ev else ev["train"]["mse"]
        val_s = val_raw if ep == 0 or cfg["val_ema"] <= 0 else cfg["val_ema"] * val_s + (1 - cfg["val_ema"]) * val_raw
        # Checkpoint selection and early stopping only from MIN_EPOCHS on (MIN_EPOCHS = EPOCHS -> last epoch).
        val = val_s if ep + 1 >= cfg["min_epochs"] else float("inf")
        R = model.R().detach().cpu().numpy()
        line = (f"ep {ep + 1:3d} | mse {acc[0] / nb:.6f} dloss {acc_l / nb:.6f} cont {acc_c / nb:.3e} nn {acc[1] / nb:.2e} lap {acc[2] / nb:.2e} | "
                f"PSNR tr {ev['train']['psnr']:.3f} va {ev.get('val', {}).get('psnr', float('nan')):.3f} "
                f"te {ev.get('test', {}).get('psnr', float('nan')):.3f} | Diso {np.round(model.log_diso.exp().detach().cpu().numpy(), 3).tolist()} "
                f"R0 {R[0, 0]:.3f} R2/R0 {R[0, 1] / R[0, 0]:.3f} | {time.time() - te:.1f}s")
        nbd = nb if cfg["dec_every"] == 1 else max(n_dec_steps, 1)
        n_dec_steps = 0
        if dec_on:
            nb_print = nb
            nb = nbd
            line += (f" | dec ard {acc_d[0] / nb:.4f} sep {acc_d[1] / nb:.4f} lobes(f>0.1) {acc_d[2] / nb:.3f} "
                     f"minor frac {acc_d[3] / nb:.4f}")
            nb = nb_print
        if radial_on:
            ld = model.radial.log_dev().cpu().numpy()
            with torch.no_grad():
                Rc = model.radial(b_curve.to(model.R_init.device)).cpu().numpy()
            rrec = {"epoch": ep + 1, "R_shells": R.tolist(), "log_dev": ld.tolist(), "max_abs_log_dev": float(np.abs(ld).max()),
                    "max_abs_log_dev_per_degree": np.abs(ld).max(0).tolist(), "cap_projections": n_cap_proj,
                    "b_curve": b_curve.tolist(), "R_curve": Rc.tolist()}
            with open(run_dir / "radial.jsonl", "a") as fh:
                fh.write(json.dumps(rrec) + "\n")
            line += (f" | radial max|log dev| {rrec['max_abs_log_dev']:.4f} per l "
                     f"{np.round(rrec['max_abs_log_dev_per_degree'], 4).tolist()} cap-proj {n_cap_proj}")
            n_cap_proj = 0
        hist.append({"epoch": ep + 1, **{k: v["psnr"] for k, v in ev.items()}})
        if lsn_on:
            rec_l = {"epoch": ep + 1, "sigma": lsn_logsig.exp().tolist(), "w": lsn_w.tolist()}
            if lsn_full:   # implied share of the b0 group in the weighted data loss (last batch)
                sh = (lsn_n * m_s * lsn_w) / (lsn_n * m_s * lsn_w).sum()
                rec_l["share"] = sh.tolist()
            lsn_hist.append(rec_l)
            with open(run_dir / "lsn.jsonl", "a") as fh:
                fh.write(json.dumps(rec_l) + "\n")
            line += " | LSN sigma " + json.dumps([round(x, 5) for x in rec_l["sigma"]]) + " w " + json.dumps([round(x, 4) for x in rec_l["w"]])
        if ep + 1 >= cfg["min_epochs"] and val <= best:
            best, best_ep, bad = val, ep + 1, 0
            if radial_on:
                from radial import baked_state_dict
                rad_extra = {"model": baked_state_dict(model), "R_init": R.astype(np.float64), "R_table": R_init,
                             "radial": {"state": model.radial.state_dict(), "meta": model.radial.meta()}}
            else:
                rad_extra = {}
            torch.save({"model": model.state_dict(), "cfg": cfg, "R_init": R_init, "iso_table": iso_table,
                        "sigma_abs": sigma_abs, "sigma_vol": sigma_vol,
                        "shell_q": [g["q"] for g in groups], "shells": [g["shell"] for g in groups],
                        "b_max": subj.b_max, "b0_scale": gd.b0_scale, "response_evals": evals.tolist(),
                        "data_dir": str(data_dir), "epoch": ep + 1, "eval": ev,
                        "diag": {"target": cfg["target"], "c0_b0": cfg.get("c0_b0"), "coords": cfg["coords"],
                                 "pred_clip": cfg["pred_clip"], "slab": cfg.get("slab")},
                        "lsn": lsn_hist[-1] if lsn_on else None, **rad_extra},
                       run_dir / "checkpoints" / "best_model.pt")
            line += " *"
            best_ev = ev
        else:
            bad += 1
        print(line)
        if ep + 1 >= cfg["min_epochs"] and bad >= cfg["patience"]:
            print(f"early stop at epoch {ep + 1}")
            break
    res = {"best_epoch": best_ep, "best_eval_mask_full": best_ev, "cfg": cfg, "minutes": (time.time() - t0) / 60,
           "history": hist}
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(f"BEST ep {best_ep}: " + " ".join(f"{k} {v['psnr']:.3f}" for k, v in best_ev.items())
          + f" | total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
