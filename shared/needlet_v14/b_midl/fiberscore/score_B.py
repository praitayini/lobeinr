"""Fiber (fixel) scorer for model B (lobe students), with the teacher scored the same way on every call.

Usage:
  score_B.py --subject S [--tag sp6] --student NAME=DIR [--student ...] [--acc NAME=SCORE_JSON] [--out JSON]

For every method, fixels are compared against two references built from the independent reference fODF:
  ref_f2f   fod2fixel (FMLS defaults) of data_v14/<S>/ref/fod/wmfod.nii.gz   (as fixel_val_v14.py)
  ref_bh    Bingham readout of the reference fODF (fod2fixel count/init, order-8 dispersion; as fair_lobe_v14.py)
Methods:
  teacher_f2f   fod2fixel of the teacher (final_single) refit over the FA>0.2 WM mask
  teacher_bh    Bingham readout of that refit (results_v14/<S>/<T>/final_single_bingham_wm_fx_shdisp)
  <student>     the student's OWN lobes (peaks.nii.gz = w_k u_k, lobes.nii.gz = (w_k, kappa_k); lobes_bingham.nii.gz
                if present). Dispersion of every lobe = order-8 band-limited lobe mass / peak amplitude, the fod2fixel
                -disp definition (Watson: from kappa; Bingham: from kappa, beta).
Metrics (fixel_val_v14.metrics, WM = ref FA>0.2 mask, crossing = ref fod2fixel count >= 2), plus
  disp_rho_dominant  as fixel_val_v14, but every lobe of a lobe method carries its own dispersion (fixel_val's
                student() fills only the dominant lobe, so a reference-dominant fixel matched to a non-dominant lobe
                got dispersion 0); NaN-free version = disp_rho_all.
  disp_rho_dd   Spearman rho of dominant-lobe dispersion over voxels where the reference dominant fixel is matched
                to the method's dominant fixel (frac_dd = fraction of voxels where that holds).
  fixel_precision / recall / f1   matched fixels / method fixels, / reference fixels, and their harmonic mean
                (count-threshold-free summary of detection: more lobes buy recall at the cost of precision).
Refit ACC is copied from the eval_v14 score JSON (fodf.refit.msmt.acc) when one is found or given with --acc.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.stats import spearmanr

V14 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(V14))
from fixel_val_v14 import MAXF, ROOT, fixels, match, metrics  # noqa: E402

FS = V14 / "b_midl/fiberscore"


def ref_bingham_dir(S: str) -> Path:
    p = ROOT / "results_v14" / S / "ref_bingham_fx_shdisp"
    return p if p.exists() else FS / "ref_bingham" / S / "ref_bingham_fx_shdisp"


def load_lobes(peaks: np.ndarray, inv_disp: np.ndarray) -> dict:
    """peaks (V, 9) w_k u_k; inv_disp (V, 3) 1/disp per lobe in the same order as the peaks."""
    pk = np.nan_to_num(peaks).reshape(-1, 3, 3)
    w = np.linalg.norm(pk, axis=-1)
    u = pk / np.maximum(w, 1e-12)[..., None]
    disp = np.where(np.isnan(inv_disp), np.nan, np.where(inv_disp > 0, 1.0 / np.maximum(np.nan_to_num(inv_disp), 1e-12), 0.0))
    order = np.argsort(-w, 1)
    w, disp = np.take_along_axis(w, order, 1), np.take_along_axis(disp, order, 1)
    u = np.take_along_axis(u, order[..., None], 1)
    V = len(w)
    D, A, S = np.zeros((V, MAXF, 3), np.float32), np.zeros((V, MAXF), np.float32), np.zeros((V, MAXF), np.float32)
    D[:, :3], A[:, :3], S[:, :3] = u, w, disp
    return {"dirs": D, "afd": A, "disp": S, "count": (w > 0).sum(1)}


def readout_dir(d: Path, mask: np.ndarray) -> dict:
    """Bingham readout *_shdisp dir: lobes.nii.gz channel 2 = 1/disp for every lobe."""
    pk = np.asarray(nib.load(str(d / "peaks.nii.gz")).dataobj, np.float32)[mask]
    lob = np.asarray(nib.load(str(d / "lobes.nii.gz")).dataobj, np.float32)[mask].reshape(-1, 3, 2)
    return load_lobes(pk, lob[..., 1])


def _k8(t: torch.Tensor) -> torch.Tensor:
    """sum over even l <= 8 of (2l+1)/(4 pi) P_l(t): the order-8 band-limited delta kernel."""
    p0, p1, out = torch.ones_like(t), t, (1 / (4 * math.pi)) * torch.ones_like(t)
    for l in range(1, 8):
        p0, p1 = p1, ((2 * l + 1) * t * p1 - l * p0) / (l + 1)
        if (l + 1) % 2 == 0:
            out = out + (2 * (l + 1) + 1) / (4 * math.pi) * p1
    return out


def unit_peak_amp(k1: np.ndarray, k2: np.ndarray, n_quad: int = 512, chunk: int = 65536) -> np.ndarray:
    """Peak amplitude of the order-8 projection of the unit-mass lobe exp(k1((u.d)^2-1) + k2((v.d)^2-1)) at u.
    1 / amplitude = fod2fixel's -disp of the band-limited lobe. With t = u.d the azimuthal integral is analytic
    (2 pi e^x I0(x), x = k2 (1 - t^2) / 2), so amplitude = E[K8(t)] under a 1-D density, by Gauss-Legendre in theta."""
    from scipy.special import i0e
    x, wq = np.polynomial.legendre.leggauss(n_quad)
    th = (x + 1) * math.pi / 4
    wt = wq * math.pi / 4 * np.sin(th)
    t = np.cos(th)
    kern = _k8(torch.tensor(t, dtype=torch.float64)).numpy()
    out = np.zeros(len(k1), np.float32)
    for i in range(0, len(k1), chunk):
        K1, K2 = k1[i:i + chunk, None], k2[i:i + chunk, None]
        q = K2 * (1 - t ** 2) / 2
        dens = np.exp(K1 * (t ** 2 - 1) + 2 * q - K2) * i0e(q) * wt
        out[i:i + chunk] = (dens @ kern) / dens.sum(-1)
    return out


def student_dir(d: Path, mask: np.ndarray) -> tuple[dict, dict]:
    pk = np.asarray(nib.load(str(d / "peaks.nii.gz")).dataobj, np.float32)[mask]
    lob = np.asarray(nib.load(str(d / "lobes.nii.gz")).dataobj, np.float32)[mask].reshape(-1, 3, 2)
    kmap = np.rint(np.asarray(nib.load(str(d / "k_map.nii.gz")).dataobj, np.float32)[mask]).astype(int)
    kap = lob[..., 1]
    beta = np.zeros_like(kap)
    shape = "watson"
    if (d / "lobes_bingham.nii.gz").exists():
        bh = np.asarray(nib.load(str(d / "lobes_bingham.nii.gz")).dataobj, np.float32)[mask].reshape(-1, 3, 6)
        beta, shape = bh[..., 2], "bingham"
    # predict_v14 writes kappa in the pre-rule order (sorted by w) but peaks / w after the own-peak merge-and-drop
    # rule. Kept lobes keep their relative order, so post index j is the j-th kept pre-rule lobe: unambiguous when
    # all K lobes are kept or only the dominant one; for K = 3 with 2 kept the second lobe's kappa is unknown (NaN).
    w_post = np.linalg.norm(np.nan_to_num(pk).reshape(-1, 3, 3), axis=-1)
    n_post = (w_post > 0).sum(1)
    on = kap > 0
    amp = np.zeros_like(kap)
    amp[on] = unit_peak_amp(kap[on].astype(np.float64), np.minimum(beta[on], kap[on]).astype(np.float64))
    inv = np.zeros_like(kap)
    inv[:, 0] = np.where(n_post >= 1, amp[:, 0], 0)
    full = (n_post == kmap) & (n_post >= 2)
    inv[full, 1:] = amp[full, 1:]
    amb = (kmap == 3) & (n_post == 2)
    inv[amb, 1] = np.nan
    info = {"shape": shape, "lobe_count_frac_1_2_3": [float((n_post == k).mean()) for k in (1, 2, 3)],
            "k_map_frac_1_2_3": [float((kmap == k).mean()) for k in (1, 2, 3)],
            "nondominant_disp_unknown_frac": float(amb.mean()),
            "median_dom_disp": float(np.median(1 / np.maximum(inv[n_post >= 1, 0], 1e-9)))}
    return load_lobes(pk, inv), info


def extra(ref: dict, met: dict, sel: np.ndarray) -> dict:
    rv, mv = ref["afd"][sel] > 0, met["afd"][sel] > 0
    mi, _ = match(ref["dirs"][sel], rv, met["dirs"][sel], mv)
    dd = mi[:, 0] == 0
    dom = mi[:, 0] >= 0
    md = met["disp"][sel]
    rd = ref["disp"][sel][:, 0]
    x = md[dom, mi[dom, 0]]
    ok = np.isfinite(x)
    out = {"disp_rho_dd": float(spearmanr(md[dd, 0], rd[dd])[0]) if dd.sum() > 2 else None,
           "frac_dd": float(dd.mean()),
           "disp_rho_all": float(spearmanr(x[ok], rd[dom][ok])[0]) if ok.sum() > 2 else None,
           "disp_rho_all_n_unknown": int((~ok).sum())}
    nm = (mi >= 0).sum()
    prec, rec = nm / max(mv.sum(), 1), nm / max(rv.sum(), 1)
    out.update({"fixel_precision": float(prec), "fixel_recall": float(rec),
                "fixel_f1": float(2 * prec * rec / max(prec + rec, 1e-12))})
    return out


def find_acc(S: str, T: str, name: str) -> tuple[float | None, str | None]:
    cands = [FS / "eval/scores" / S / T / f"{name}.json",
             V14 / "abl/eval_n4/scores" / S / T / f"{name}.json",
             ROOT / "results_v14/eval/ref_v14/scores" / S / T / f"{name}.json"]
    for c in cands:
        if c.exists():
            try:
                return float(json.loads(c.read_text())["fodf"]["refit"]["msmt"]["acc"]), str(c)
            except KeyError:
                continue
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", default="sp6")
    ap.add_argument("--student", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--acc", action="append", default=[], help="NAME=score JSON (eval_v14) or NAME=<float>")
    ap.add_argument("--teacher-acc", default=None, help="teacher score JSON (default: eval_n4 for 100610, ref_v14 else)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    S = a.subject if a.subject.startswith("hcp_") else f"hcp_sub{a.subject}"
    T = a.tag
    R = ROOT / "data_v14" / S / "ref"
    mpath = R / "wm_mask_fa02.nii.gz"
    mask = nib.load(str(mpath)).get_fdata() > 0
    W = FS / "work" / S

    W.mkdir(parents=True, exist_ok=True)
    lk = open(W / ".lock", "w")
    fcntl.flock(lk, fcntl.LOCK_EX)   # fod2fixel caches are shared between concurrent calls
    refs = {"ref_f2f": fixels(R / "fod/wmfod.nii.gz", mpath, W / "ref_fixels"),
            "ref_bh": readout_dir(ref_bingham_dir(S), mask)}
    cross = refs["ref_f2f"]["count"] >= 2
    allv = np.ones_like(cross)
    meths = {"teacher_f2f": fixels(V14 / "abl/eval_fixel/fodf" / S / T / "final_single/refit_wm/fod.nii.gz", mpath,
                                   W / "teacher_refit_fixels"),
             "teacher_bh": readout_dir(ROOT / "results_v14" / S / T / "final_single_bingham_wm_fx_shdisp", mask)}
    fcntl.flock(lk, fcntl.LOCK_UN)
    accs = {}
    tname = "teacher_final_single" if S == "hcp_sub100610" else "final_single"
    ta, tsrc = (find_acc(S, T, tname) if a.teacher_acc is None
                else (float(json.loads(Path(a.teacher_acc).read_text())["fodf"]["refit"]["msmt"]["acc"]), a.teacher_acc))
    accs["teacher_f2f"] = accs["teacher_bh"] = {"refit_acc": ta, "src": tsrc}
    info = {}
    accmap = dict(s.split("=", 1) for s in a.acc)
    for spec in a.student:
        n, p = spec.split("=", 1)
        meths[n], info[n] = student_dir(Path(p), mask)
        if n in accmap:
            v = accmap[n]
            try:
                accs[n] = {"refit_acc": float(v), "src": "cli"}
            except ValueError:
                accs[n] = {"refit_acc": float(json.loads(Path(v).read_text())["fodf"]["refit"]["msmt"]["acc"]), "src": v}
        else:
            acc, src = find_acc(S, T, n)
            if acc is None:
                acc, src = find_acc(S, T, Path(p).name)
            accs[n] = {"refit_acc": acc, "src": src}
        info[n]["dir"] = p
    res = {"subject": S, "tag": T, "mask": str(mpath), "ref_bingham": str(ref_bingham_dir(S)),
           "ref_count_frac_1_2_3+": [float((np.minimum(refs["ref_f2f"]["count"], 3) == k).mean()) for k in (1, 2, 3)],
           "acc": accs, "student_info": info, "methods": {}}
    for mn, met in meths.items():
        res["methods"][mn] = {}
        for rn, rf in refs.items():
            res["methods"][mn][rn] = {}
            for reg, sel in (("wm", allv), ("crossing", cross)):
                m = metrics(rf, met, sel)
                m.update(extra(rf, met, sel))
                res["methods"][mn][rn][reg] = m
            w = res["methods"][mn][rn]["wm"]
            print(f"{S} {mn:22s} vs {rn:7s} WM: count {w['count_agreement']:.3f} false {w['method_false_fixels_per_vox']:.3f} "
                  f"ang {w['ang_err_mean']:.2f} frac r {w['frac_r']:.3f} disp rho {w['disp_rho_dominant']:.3f} "
                  f"(all {w['disp_rho_all']:.3f}, dd {w['disp_rho_dd']:.3f}) | ACC {accs[mn]['refit_acc']}", flush=True)
    out = a.out or FS / "scores" / f"{S}_{T}_{'_'.join(sorted(info)) or 'teacher'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
