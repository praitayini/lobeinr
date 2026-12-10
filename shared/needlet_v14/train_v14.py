"""Train Needlet v14 (orientation-field INR, K = 1, 2, 3 candidates, v11 forward model) on one subject / split.

Env (required): DATA_DIR, RUN_DIR, SPLIT_TAG. Optional (defaults):
  encoding   ENC (pfourier | fourier | hash), FOURIER_N (256), FOURIER_SIGMA (4), FF_PROG (0: fraction of training over
             which Fourier frequencies are unmasked coarse-to-fine), HASH_* as v11
  trunk      TRUNK (mlp | needlet), HIDDEN (256), LAYERS (3), ACT (silu), NEEDLET_L (4), NEEDLET_SCALE0 (4),
             NEEDLET_INIT (note | siren), NEEDLET_W0 (1)
  lobes      KAPPA_MODE (free | global | fixed), KAPPA_INIT (20), KAPPA_MIN (1), KAPPA_MAX (200)
  forward    RESPONSE (dhollander), LEARN_R (0, must stay 0 here), N_ISO (2), ISO_DH (0), USE_S0 (1), B0_FIT (1)
  K loss     LOSS_K (soft | hard | sum), TAU (auto = TAU_SCALE x 2 median sigma_att^2 from SIGMA_FILE, or a number),
             TAU_SCALE (1), ALPHA (0), KSUM_STEPS (0: initial steps trained with LOSS_K=sum)
  warm start PEAKS_DIR (experiments/needlet_v14/peaks/<S>/<T>), WARM_STEPS (500), LAMBDA_WARM (0.05); the direction
             term exists only for global step < WARM_STEPS and is then removed
  continuity LAMBDA_CURV (0), CURV_H (1 voxel), CURV_VOX (512)
  distill    DISTILL_FOD (fod_sh.nii.gz of a model trained on the same split's training data), DISTILL_STEPS (0),
             LAMBDA_DISTILL (1): SH L2 of every candidate's fODF to that fODF, only for step < DISTILL_STEPS
  teacher    DISTILL_ANNEAL (1: lambda = LAMBDA_DISTILL x (1 - step / DISTILL_STEPS), linear to 0), NN_MODE (v11 | inr),
             WARM_LOBES (npz from lobefit_full_v14.py: per-voxel u/w/kappa for K = 1, 2, 3), WARM_LOBE_STEPS,
             LAMBDA_WARM_LOBE: supervised warm start of every candidate's lobes toward the teacher's lobe fit
  peaks      TEACHER_PEAKS (npz with pk_u (X,Y,Z,3,3) bvec frame, pk_n: teacher sh2peaks with the eval thresholds),
             LAMBDA_PK, COUNT_HEAD (1: 3 count logits trained by CE to the teacher's peak count), KSEL (posterior | count):
             peak-matched student; direction (warm_loss) + count CE, weight LAMBDA_PK x the distillation anneal
  hybrid     SH_RES (0 | 4 | 8: free SH residual over 2 <= l <= SH_RES added to each candidate's lobe fODF),
             LAMBDA_RES (0.1: L2 on the residual coefficients, sum over coefs, mean over voxels and candidates)
  opt        EPOCHS (30), BATCH (2048), LR (2e-3), LR_GRID (1e-2), LAMBDA_NN (0), SEED (0)
  out        OUT (if set, predict_v14.write_outputs after training)
Checkpoint = last epoch (no selection on any direction set).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim.lr_scheduler import OneCycleLR  # noqa: E402

from data_v11 import (attenuation_full, coords_of, estimate_response, estimate_response_mrtrix,  # noqa: E402
                      frame_matrix, load_subject, shell_groups, sigma_attenuation)
from model_v11 import response_zonal, sh_basis  # noqa: E402
from model_v14 import KS, LOBE_K, OrientationField, k_loss, k_posterior  # noqa: E402

ROOT = Path(os.environ["ANGULAR_SR"])


def env(k, d, t=str):
    return t(os.environ.get(k, d))


def build_cfg(shape) -> dict:
    return {
        "split_tag": env("SPLIT_TAG", "v7"), "split_dir": env("SPLIT_DIR", ""),
        "epochs": env("EPOCHS", 30, int), "batch": env("BATCH", 2048, int), "lr": env("LR", 2e-3, float),
        "lr_grid": env("LR_GRID", 1e-2, float), "seed": env("SEED", 0, int), "ff_seed": env("FF_SEED", 0, int),
        "enc": env("ENC", "pfourier"), "fourier_n": env("FOURIER_N", 256, int), "fourier_sigma": env("FOURIER_SIGMA", 4.0, float),
        "ff_prog": env("FF_PROG", 0.0, float),
        "hash_levels": env("HASH_LEVELS", 16, int), "hash_feat": env("HASH_FEAT", 2, int), "hash_log2t": env("HASH_LOG2T", 19, int),
        "hash_base": env("HASH_BASE", 16, int), "hash_finest": env("HASH_FINEST", 0, int) or int(max(shape)),
        "trunk": env("TRUNK", "mlp"), "hidden": env("HIDDEN", 256, int), "layers": env("LAYERS", 3, int), "act": env("ACT", "silu"),
        "needlet_L": env("NEEDLET_L", 4, int), "needlet_scale0": env("NEEDLET_SCALE0", 4.0, float),
        "needlet_init": env("NEEDLET_INIT", "note"), "needlet_w0": env("NEEDLET_W0", 1.0, float),
        "kappa_mode": env("KAPPA_MODE", "free"), "kappa_init": env("KAPPA_INIT", 20.0, float),
        "kappa_min": env("KAPPA_MIN", 1.0, float), "kappa_max": env("KAPPA_MAX", 200.0, float),
        "response": env("RESPONSE", "dhollander"), "learn_r": env("LEARN_R", 0, int), "r_log_max": 0.0,
        "n_iso": env("N_ISO", 2, int), "iso_dh": env("ISO_DH", 0, int), "use_s0": env("USE_S0", 1, int),
        "b0_fit": env("B0_FIT", 1, int), "use_b0": 0, "sh_order": 8, "amp": 0,
        "loss_k": env("LOSS_K", "soft"), "tau": env("TAU", "auto"), "tau_scale": env("TAU_SCALE", 1.0, float),
        "alpha": env("ALPHA", 0.0, float), "ksum_steps": env("KSUM_STEPS", 0, int),
        "peaks_dir": env("PEAKS_DIR", ""), "warm_steps": env("WARM_STEPS", 500, int), "lambda_warm": env("LAMBDA_WARM", 0.05, float),
        "lambda_curv": env("LAMBDA_CURV", 0.0, float), "curv_h": env("CURV_H", 1.0, float), "curv_vox": env("CURV_VOX", 512, int),
        "lambda_nn": env("LAMBDA_NN", 0.0, float), "sh_res": env("SH_RES", 0, int), "distill_fod": env("DISTILL_FOD", ""),
        "distill_steps": env("DISTILL_STEPS", 0, int), "lambda_distill": env("LAMBDA_DISTILL", 1.0, float), "lambda_res": env("LAMBDA_RES", 0.1, float),
        "nn_mode": env("NN_MODE", "v11"), "distill_anneal": env("DISTILL_ANNEAL", 0, int),
        "warm_lobes": env("WARM_LOBES", ""), "warm_lobe_steps": env("WARM_LOBE_STEPS", 0, int),
        "lambda_warm_lobe": env("LAMBDA_WARM_LOBE", 1.0, float),
        "teacher_peaks": env("TEACHER_PEAKS", ""), "lambda_pk": env("LAMBDA_PK", 0.0, float),
        "count_head": env("COUNT_HEAD", 0, int), "ksel": env("KSEL", "posterior"), "sigma_file": env("SIGMA_FILE", ""),
    }


def build_kernel(subj, cfg, groups):
    """v11 kernel construction (train_v11.main), RESPONSE=dhollander or tensor; returns R_init (S, 5), iso_table, evals."""
    evals, ratio = estimate_response(subj)
    R_init = np.stack([response_zonal(evals, g["q"] * subj.b_max, order=8) for g in groups])
    iso_table = None
    if cfg["iso_dh"]:
        _, iso = estimate_response_mrtrix(subj, algo="dhollander", return_iso=True)
        iso_table = np.stack([iso["gm"][1:] / iso["gm"][0], iso["csf"][1:] / iso["csf"][0]], 1)
        cfg["n_iso"] = 2
    if cfg["response"] == "dhollander":
        norm = np.sqrt(4 * np.pi / (2 * np.arange(0, 9, 2) + 1))
        rows = estimate_response_mrtrix(subj, algo="dhollander")
        assert len(rows) == len(groups) + 1, f"dhollander rows {len(rows)} != 1 + {len(groups)} shells"
        R_dh = []
        for i in range(len(groups)):
            Ri = rows[i + 1] * norm * np.sqrt(4 * np.pi) / rows[0, 0]
            n_ok = int(np.max(np.nonzero(Ri)[0])) + 1 if np.any(Ri) else 1
            if n_ok < 5:
                t = R_init[i]
                Ri[n_ok:5] = t[n_ok:5] * (Ri[n_ok - 1] / t[n_ok - 1])
                print(f"shell {groups[i]['shell']}: dhollander lmax {2 * (n_ok - 1)}, l > {2 * (n_ok - 1)} from tensor kernel")
            R_dh.append(Ri)
        R_init = np.stack(R_dh)
        print(f"dhollander WM response rows {np.round(rows, 1).tolist()}")
    return R_init, iso_table, evals


class GPUData:
    def __init__(self, subj, device, peaks_dir: Path | None):
        m = subj.mask_full
        self.vox = np.argwhere(m)
        b0m = np.maximum(subj.b0_mean[m], 50.0)
        self.A_b0 = torch.from_numpy((np.maximum(subj.data[m][:, subj.b0_idx], 0) / b0m[:, None]).astype(np.float32)).to(device)
        self.coords = torch.from_numpy(coords_of(self.vox, m.shape)).to(device)
        self.step = torch.from_numpy(2.0 / np.array(m.shape, np.float32)).to(device)
        self.A = torch.from_numpy(attenuation_full(subj, clip=False)).to(device)
        self.train_vox = torch.from_numpy(np.where(subj.mask_train[m])[0]).to(device)
        self.peaks = self.npk = None
        if peaks_dir is not None:
            self.peaks = torch.from_numpy(np.load(peaks_dir / "peak_dirs.npy")[m]).to(device)    # (N, 3, 3)
            self.npk = torch.from_numpy(np.load(peaks_dir / "num_peaks.npy")[m]).long().to(device)


PERMS = {K: torch.tensor(list(itertools.permutations(range(K))), dtype=torch.long) for K in KS}
LOBE_SL = {}
_j = 0
for _K in KS:
    LOBE_SL[_K] = slice(_j, _j + _K)
    _j += _K


def warm_loss(u: torch.Tensor, P: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Direction-only warm start: lobes of candidate K vs the top-K training-only peaks, best permutation of 1 - |u.p|^2
    (fractions never enter the matching)."""
    tot, cnt = u.new_zeros(()), u.new_zeros(())
    for K in KS:
        uk = u[:, LOBE_SL[K]]                                          # (V, K, 3)
        pk = P[:, :K]                                                  # (V, K, 3)
        valid = (torch.arange(K, device=u.device)[None] < n[:, None]).float()   # (V, K)
        c2 = torch.einsum("vkd,vjd->vkj", uk, pk) ** 2                 # (V, lobe, peak)
        perms = PERMS[K].to(u.device)                                  # (P, K): lobe i -> peak perm[i]
        cost = ((1 - c2[:, torch.arange(K, device=u.device)[None, :], perms]) * valid[:, perms]).sum(-1)  # (V, P)
        tot = tot + cost.min(-1).values.sum()
        cnt = cnt + valid.sum()
    return tot / cnt.clamp_min(1)


def residuals(model, o, gd, idx, groups, Y, cfg, split="train"):
    """(V, 3) residual sums of squares over the split's columns (+ b0 for train if B0_FIT), and the count."""
    A = gd.A[idx]
    r, n = 0.0, 0
    for si, g in enumerate(groups):
        c = g[split + "_t"]
        if len(c) == 0:
            continue
        pr = model.signal_K(o, si, Y[c])
        r = r + ((pr - A[:, None, c]) ** 2).sum(-1)
        n += len(c)
    if split == "train" and cfg["b0_fit"]:
        pr = model.signal_b0_K(o)
        r = r + ((pr[:, :, None] - gd.A_b0[idx][:, None, :]) ** 2).sum(-1)
        n += gd.A_b0.shape[1]
    return r, n


def curvature_loss(model, o, coords, Fm, step, cfg):
    """Along-fiber change of each fiber field: 1 - max_j |u_k(x) . u_j(x + h u_k)| over the SAME candidate's lobes j
    (neighbor matched by |u.u'| only), weighted by w_k (detached), averaged over lobes and candidates."""
    V = min(cfg["curv_vox"], coords.shape[0])
    u, w = o["u"][:V], o["w"][:V].detach()
    sgn = (torch.randint(0, 2, (V, u.shape[1], 1), device=u.device).float() * 2 - 1)
    dx = (sgn * u @ Fm.T) * cfg["curv_h"] * step                      # (V, 6, 3)
    xs = (coords[:V, None, :] + dx).reshape(-1, 3)
    u2 = model.lobes(xs)["u"].view(V, u.shape[1], u.shape[1], 3)       # (V, lobe k, lobe j at x + h u_k, 3)
    tot = 0.0
    wsum = 0.0
    for K in KS:
        sl = LOBE_SL[K]
        a = u[:, sl]                                                     # (V, K, 3)
        b = u2[:, sl][:, :, sl]                                          # (V, K, K, 3)
        cs = torch.einsum("vkd,vkjd->vkj", a, b).abs().max(-1).values    # (V, K)
        ww = w[:, sl]
        tot = tot + (ww * (1 - cs ** 2)).sum()
        wsum = wsum + ww.sum()
    return tot / (wsum + 1e-8)


@torch.no_grad()
def evaluate(model, gd, groups, Y, cfg, batch=32768) -> dict:
    """PSNR (unclipped attenuation, all mask_full voxels) of the MAP-K and posterior-mean predictions per split; the
    posterior uses training residuals only."""
    model.eval()
    se = {s: np.zeros(2) for s in ("train", "val", "test")}
    n = {s: 0 for s in se}
    kcount = np.zeros(3)
    N = gd.coords.shape[0]
    for s in range(0, N, batch):
        idx = torch.arange(s, min(N, s + batch), device=gd.coords.device)
        o = model(gd.coords[idx])
        r, _ = residuals(model, o, gd, idx, groups, Y, cfg, "train")
        post = k_posterior(r, cfg["tau_val"], cfg["alpha"])
        kmap = post.argmax(-1)
        kcount += np.bincount(kmap.cpu().numpy(), minlength=3)
        for si, g in enumerate(groups):
            for split in se:
                c = g[split + "_t"]
                if len(c) == 0:
                    continue
                pr = model.signal_K(o, si, Y[c]).clamp_min(0)
                pm = pr[torch.arange(len(idx), device=pr.device), kmap]
                pe = (post[:, :, None] * pr).sum(1)
                tgt = gd.A[idx][:, c]
                se[split] += [float(((pm - tgt) ** 2).sum()), float(((pe - tgt) ** 2).sum())]
                n[split] += pm.numel()
    model.train()
    out = {k: {"psnr_map": 10 * math.log10(n[k] / se[k][0]), "psnr_pmean": 10 * math.log10(n[k] / se[k][1])}
           for k in se if n[k]}
    out["k_frac"] = (kcount / kcount.sum()).tolist()
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    run_dir = Path(os.environ["RUN_DIR"])
    data_dir = Path(os.environ["DATA_DIR"])
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t0 = time.time()
    tag = env("SPLIT_TAG", "v7")
    subj = load_subject(data_dir, tag, "mask_full", env("SPLIT_DIR", "") or None)
    cfg = build_cfg(subj.mask_full.shape)
    assert cfg["learn_r"] == 0, "v14 requires fixed responses (LEARN_R=0)"
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    groups = shell_groups(subj)
    R_init, iso_table, evals = build_kernel(subj, cfg, groups)
    print(f"split {tag}: train {len(subj.train_idx)} val {len(subj.val_idx)} test {len(subj.test_idx)}; "
          f"shells {[(g['shell'], round(g['q'], 4), len(g['train'])) for g in groups]}; R_init {np.round(R_init, 4).tolist()}")
    sid = data_dir.parent.name
    pdir = Path(cfg["peaks_dir"]) if cfg["peaks_dir"] else ROOT / "experiments/needlet_v14/peaks" / sid / tag
    if cfg["warm_steps"] > 0:
        info = json.loads((pdir / "info.json").read_text())
        assert info["tag"] == tag and set(info["volumes"]) <= set(subj.b0_idx.tolist()) | set(subj.train_idx.tolist()), \
            "warm-start peaks must come from b0 + training volumes of this split"
        print(f"warm-start peaks {pdir} (lmax {info['lmax']}, {info['n_train']} train dirs)")
    gd = GPUData(subj, device, pdir if cfg["warm_steps"] > 0 else None)
    if cfg["tau"] == "auto":
        sf = cfg["sigma_file"] or str(data_dir / f"sigma11_{tag}.nii.gz")
        sa = sigma_attenuation(subj, sf)
        cfg["tau_val"] = float(cfg["tau_scale"] * 2 * np.median(sa) ** 2)
        print(f"tau auto: 2 median(sigma_att)^2 x {cfg['tau_scale']} = {cfg['tau_val']:.3e} ({sf})")
    else:
        cfg["tau_val"] = float(cfg["tau"])
    if cfg["distill_steps"] > 0:
        dimg = nib.load(cfg["distill_fod"])
        assert np.allclose(dimg.affine, subj.img.affine)
        gd.fod_t = torch.from_numpy(np.asarray(dimg.dataobj, np.float32)[subj.mask_full][:, :45]).to(device)
        print(f"distillation target {cfg['distill_fod']} for {cfg['distill_steps']} steps, lambda {cfg['lambda_distill']}")
    if cfg["warm_lobe_steps"] > 0:
        z = np.load(cfg["warm_lobes"])
        m = subj.mask_full
        gd.lobe_u = torch.from_numpy(z["u"][m]).to(device)              # (N, 6, 3) lobes in LOBE_K order
        gd.lobe_w = torch.from_numpy(z["w"][m]).to(device)              # (N, 6)
        gd.lobe_lk = torch.from_numpy(np.log(np.clip(z["kappa"][m], 1.0, 200.0))).to(device)
        print(f"lobe warm start from {cfg['warm_lobes']} for {cfg['warm_lobe_steps']} steps")
    if cfg["lambda_pk"] > 0:
        z = np.load(cfg["teacher_peaks"])
        gd.tpk = torch.from_numpy(z["pk_u"][subj.mask_full]).to(device)
        gd.tnk = torch.from_numpy(z["pk_n"][subj.mask_full]).long().to(device)
        print(f"teacher peaks {cfg['teacher_peaks']}: count frac {np.bincount(z['pk_n'][subj.mask_full], minlength=4).tolist()}")
    Y = torch.from_numpy(sh_basis(subj.bvecs[subj.diff_idx], 8)[0]).to(device)
    for g in groups:
        for k in ("train", "val", "test"):
            g[k + "_t"] = torch.from_numpy(g[k]).to(device)
    Fm = torch.from_numpy(frame_matrix(subj.img.affine)).to(device)
    model = OrientationField(cfg, R_init, [g["q"] for g in groups], subj.b_max, iso_table).to(device)
    grid = list(model.enc.parameters()) if cfg["enc"] == "hash" else []
    gid = {id(p) for p in grid}
    other = [p for p in model.parameters() if id(p) not in gid and p.requires_grad]
    pg, max_lr = [{"params": other, "lr": cfg["lr"]}], [cfg["lr"]]
    if grid:
        pg.append({"params": grid, "lr": cfg["lr_grid"], "eps": 1e-15})
        max_lr.append(cfg["lr_grid"])
    opt = torch.optim.Adam(pg)
    spe = math.ceil(gd.train_vox.numel() / cfg["batch"])
    total = cfg["epochs"] * spe
    sched = OneCycleLR(opt, max_lr=max_lr, total_steps=total, pct_start=0.1, anneal_strategy="cos",
                       div_factor=10, final_div_factor=100)
    print(f"voxels {gd.coords.shape[0]}; params {sum(p.numel() for p in model.parameters()):,}; "
          f"LobeSH cond {model.lobe_sh.cond:.2f}; load {time.time() - t0:.0f}s; cfg {json.dumps(cfg)}")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    step = 0
    hist = []
    for ep in range(cfg["epochs"]):
        te = time.time()
        perm = gd.train_vox[torch.randperm(gd.train_vox.numel(), device=device)]
        acc = np.zeros(5)
        for s in range(0, perm.numel(), cfg["batch"]):
            if cfg["enc"] == "pfourier":
                model.enc.set_progress(step / max(cfg["ff_prog"] * total, 1e-9) if cfg["ff_prog"] > 0 else 1.0)
            idx = perm[s:s + cfg["batch"]]
            o = model(gd.coords[idx])
            r, nm = residuals(model, o, gd, idx, groups, Y, cfg, "train")
            mode = "sum" if step < cfg["ksum_steps"] else cfg["loss_k"]
            loss = k_loss(r, cfg["tau_val"], cfg["alpha"], mode).mean() / nm
            lw = torch.zeros((), device=device)
            if step < cfg["warm_steps"]:
                lw = warm_loss(o["u"], gd.peaks[idx], gd.npk[idx])
                loss = loss + cfg["lambda_warm"] * lw
            lam_d = 0.0
            if step < cfg["distill_steps"]:
                lam_d = cfg["lambda_distill"] * ((1 - step / cfg["distill_steps"]) if cfg["distill_anneal"] else 1.0)
                loss = loss + lam_d * ((o["f_K"] - gd.fod_t[idx][:, None]) ** 2).sum(-1).mean()
            if cfg["lambda_pk"] > 0 and step < cfg["distill_steps"]:
                lam_pk = cfg["lambda_pk"] * ((1 - step / cfg["distill_steps"]) if cfg["distill_anneal"] else 1.0)
                tn = gd.tnk[idx]
                l_pk = warm_loss(o["u"], gd.tpk[idx], tn)
                if o["count_logits"] is not None:
                    has = tn > 0
                    l_pk = l_pk + F.cross_entropy(o["count_logits"][has], (tn[has].clamp(1, 3) - 1))
                loss = loss + lam_pk * l_pk
            if step < cfg["warm_lobe_steps"]:
                cu = ((o["u"] * gd.lobe_u[idx]).sum(-1)) ** 2
                pres = (gd.lobe_w[idx] > 0.02).float()          # direction / kappa only for lobes the teacher has
                l_lobe = (pres * ((1 - cu) + 0.1 * (torch.log(o["kappa"]) - gd.lobe_lk[idx]) ** 2)
                          + 10 * (o["w"] - gd.lobe_w[idx]) ** 2)
                loss = loss + cfg["lambda_warm_lobe"] * l_lobe.mean()
            if s == 0:
                hist_lam = getattr(main, "_lam", [])
                hist_lam.append((ep + 1, lam_d))
                main._lam = hist_lam
            lc = torch.zeros((), device=device)
            if cfg["lambda_curv"] > 0 and step >= cfg["warm_steps"]:
                lc = curvature_loss(model, o, gd.coords[idx], Fm, gd.step, cfg)
                loss = loss + cfg["lambda_curv"] * lc
            if model.n_res:
                loss = loss + cfg["lambda_res"] * o["res"].pow(2).sum(-1).mean()
            if cfg["lambda_nn"] > 0:
                loss = loss + cfg["lambda_nn"] * model.nonneg_penalty(o["f_K"].reshape(-1, model.n_coef))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                post = k_posterior(r, cfg["tau_val"], cfg["alpha"])
                acc += [float(r.min(-1).values.mean() / nm), lw.item(), lc.item(), float(post[:, 1:].sum(-1).mean()),
                        float(o["kappa"].median())]
        nb = math.ceil(perm.numel() / cfg["batch"])
        ev = evaluate(model, gd, groups, Y, cfg)
        acc /= nb
        line = (f"ep {ep + 1:3d} | mse_bestK {acc[0]:.6f} warm {acc[1]:.3e} curv {acc[2]:.3e} pK>=2 {acc[3]:.3f} "
                f"kappa_med {acc[4]:.1f} | PSNR map tr {ev['train']['psnr_map']:.3f} va {ev.get('val', {}).get('psnr_map', float('nan')):.3f} "
                f"te {ev.get('test', {}).get('psnr_map', float('nan')):.3f} (pmean te {ev.get('test', {}).get('psnr_pmean', float('nan')):.3f}) "
                f"| K frac {np.round(ev['k_frac'], 3).tolist()} | {time.time() - te:.1f}s")
        print(line)
        hist.append({"epoch": ep + 1, "sec": time.time() - te, **ev})
    torch.save({"model": model.state_dict(), "cfg": cfg, "R_init": R_init, "iso_table": iso_table,
                "shell_q": [g["q"] for g in groups], "shells": [g["shell"] for g in groups], "b_max": subj.b_max,
                "response_evals": evals.tolist(), "data_dir": str(data_dir), "epoch": cfg["epochs"], "eval": ev},
               run_dir / "checkpoints" / "last.pt")
    res = {"lambda_distill_by_epoch": getattr(main, "_lam", []), "final_eval": ev, "cfg": cfg, "minutes": (time.time() - t0) / 60,
           "sec_per_epoch": float(np.mean([h["sec"] for h in hist])), "history": hist}
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(f"FINAL ep {cfg['epochs']}: " + " ".join(f"{k} {v['psnr_map']:.3f}" for k, v in ev.items() if k != "k_frac")
          + f" | {res['sec_per_epoch']:.1f} s/epoch | total {res['minutes']:.1f} min")
    if os.environ.get("OUT"):
        from predict_v14 import write_outputs
        write_outputs(model, subj, gd, groups, Y, cfg, Path(os.environ["OUT"]))
        print(f"outputs in {os.environ['OUT']} | total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
