"""Train Needlet v10 (v9 + MIN_EPOCHS: no checkpoint/early stop before it; VAL_EMA: EMA-smoothed val for both) (neural fODF field) on one subject.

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
    }


class GPUData:
    def __init__(self, subj, device, need_b0: bool, sigma_abs: float = 0.0, clip: bool = True):
        self.vox = np.argwhere(subj.mask_full)
        b0m = np.maximum(subj.b0_mean[subj.mask_full], 50.0)
        self.A_b0 = torch.from_numpy(np.clip(subj.data[subj.mask_full][:, subj.b0_idx] / b0m[:, None], 0, 2 if clip else np.inf)
                                     .astype(np.float32)).to(device)
        self.sig = torch.from_numpy((sigma_abs / b0m)[:, None].astype(np.float32)).to(device)
        self.step = torch.from_numpy((2.0 / np.array(subj.mask_full.shape, np.float32))).to(device)
        self.coords = torch.from_numpy(coords_of(self.vox, subj.mask_full.shape)).to(device)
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
    torch.backends.cuda.matmul.allow_tf32 = True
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

    gd = GPUData(subj, device, bool(cfg["use_b0"]), sigma_abs, bool(cfg["clip"]))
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
    Y = torch.from_numpy(sh_basis(subj.bvecs[subj.diff_idx], cfg["sh_order"])[0]).to(device)
    for g in groups:
        for k in ("train", "val", "test"):
            g[k + "_t"] = torch.from_numpy(g[k]).to(device)
    print(f"voxels: full {gd.coords.shape[0]}, train {gd.train_vox.numel()}; b0_scale {gd.b0_scale:.1f}; "
          f"load {time.time() - t0:.0f}s")

    model = NeuralFODF(cfg, R_init, [g["q"] for g in groups], subj.b_max, iso_table).to(device)
    grid_params = list(model.enc.parameters()) if cfg["enc"] == "hash" else []
    gid = {id(p) for p in grid_params}
    other = [p for p in model.parameters() if id(p) not in gid and p.requires_grad]
    pg = [{"params": other, "lr": cfg["lr"]}]
    max_lr = [cfg["lr"]]
    if grid_params:
        pg.append({"params": grid_params, "lr": cfg["lr_grid"], "eps": 1e-15})
        max_lr.append(cfg["lr_grid"])
    opt = torch.optim.Adam(pg)
    steps_per_epoch = math.ceil(gd.train_vox.numel() / cfg["batch"])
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
    best, best_ep, bad = float("inf"), -1, 0
    hist = []
    for ep in range(cfg["epochs"]):
        te = time.time()
        perm = gd.train_vox[torch.randperm(gd.train_vox.numel(), device=device)]
        acc = np.zeros(3)
        acc_c = 0.0
        for s in range(0, perm.numel(), cfg["batch"]):
            idx = perm[s:s + cfg["batch"]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg["amp"])):
                o = model(gd.coords[idx], gd.patches(idx))
            A = gd.A[idx]
            sq = 0.0
            sq_mse = 0.0
            sg = gd.sig[idx]
            sga = gd.sig_att[idx] if gd.sig_att is not None else None
            for si, g in enumerate(groups):
                c = g["train_t"]
                pr = model.signal(o, si, Y[c])
                if cfg["rician"]:
                    pr = rician_mean(pr, sg, cfg['rician'])
                r2 = data_term(pr, A[:, c], None if sga is None else sga * sig_scale[si], ep)
                sq_mse = sq_mse + ((pr - A[:, c]) ** 2).detach().sum()
                sq = sq + (r2 * gd.w[idx] if gd.w is not None else r2).sum()
            wb = gd.w[idx] if gd.w is not None else 1.0
            if cfg["b0_fit"] and cfg["lossw"] == "inr":
                # INR: the MEAN b0 is one target, weighted by the number of directions per shell
                pr = model.signal_b0(o)
                n_per_shell = sum(len(g["train"]) for g in groups) / len(groups)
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
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            acc += [mse_plain.item(), l_nn.item(), l_lap.item()]
        if sched_ep is not None:
            sched_ep.step()
        nb = math.ceil(perm.numel() / cfg["batch"])
        ev = evaluate(model, gd, groups, Y, cfg)
        val_raw = ev["val"]["mse"] if "val" in ev else ev["train"]["mse"]
        val_s = val_raw if ep == 0 or cfg["val_ema"] <= 0 else cfg["val_ema"] * val_s + (1 - cfg["val_ema"]) * val_raw
        # Checkpoint selection and early stopping only from MIN_EPOCHS on (MIN_EPOCHS = EPOCHS -> last epoch).
        val = val_s if ep + 1 >= cfg["min_epochs"] else float("inf")
        R = model.R().detach().cpu().numpy()
        line = (f"ep {ep + 1:3d} | mse {acc[0] / nb:.6f} cont {acc_c / nb:.3e} nn {acc[1] / nb:.2e} lap {acc[2] / nb:.2e} | "
                f"PSNR tr {ev['train']['psnr']:.3f} va {ev.get('val', {}).get('psnr', float('nan')):.3f} "
                f"te {ev.get('test', {}).get('psnr', float('nan')):.3f} | Diso {np.round(model.log_diso.exp().detach().cpu().numpy(), 3).tolist()} "
                f"R0 {R[0, 0]:.3f} R2/R0 {R[0, 1] / R[0, 0]:.3f} | {time.time() - te:.1f}s")
        hist.append({"epoch": ep + 1, **{k: v["psnr"] for k, v in ev.items()}})
        if ep + 1 >= cfg["min_epochs"] and val <= best:
            best, best_ep, bad = val, ep + 1, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "R_init": R_init, "iso_table": iso_table,
                        "sigma_abs": sigma_abs, "sigma_vol": sigma_vol,
                        "shell_q": [g["q"] for g in groups], "shells": [g["shell"] for g in groups],
                        "b_max": subj.b_max, "b0_scale": gd.b0_scale, "response_evals": evals.tolist(),
                        "data_dir": str(data_dir), "epoch": ep + 1, "eval": ev},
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
