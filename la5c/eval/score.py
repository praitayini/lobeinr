"""One evaluation entry point for the paper: score.py <subject> <setting> <method> -> results/<S>/<setting>/<method>/metrics.json

Prediction: runs/<S>/<setting>/<method>/ (predicted_full.nii.gz in staged order; optional fod_sh.nii.gz + s0.nii.gz =
our own fODF, wmfod.nii.gz = a baseline's own fODF). Reference: data/<S>/ref (full-data dir96+dir97 MSMT-CSD, DTI).
This file only wires the validated scorers together; the metric code is imported unchanged from:
  experiments/eval_v14/score_v14.py   Ctx, measured volumes, responses (dhollander b0 + train), MSMT-CSD refit commands,
                                      score_signal (PSNR), score_fod (ACC l>=1, peak metrics on the fixed 25% WM sample)
  experiments/eval_v14/dti_v14.py     tensor fit with the 1% b0 floor (reference and method), compare()
  needlet_v14/fixel_val_v14.py        fixels() (fod2fixel defaults), metrics(), match()
  b_midl/fiberscore/score_B.py        extra() (F1, precision, recall)
  b_midl/final_eval/code/fe.py        f2f(threshold), score(), build_own_s0(), decompose(), rule_met()   (= ho_eval.py)
  b_midl/heldout_r2b/code/fod_diag.py analyse()  (= sharp_ho.py lobe2_rec)
Steps (each cached in eval/work/<S>/<setting>/<method>/, --force to redo):
  signal  per test shell: PSNR / noise-free PSNR (score_v14), NRMSE and SSIM of the attenuation vs the measured test
          volumes and NRMSE vs the noise-free reference (ref per-shell SH fit), in the brain (signal mask) and WM masks
  refit   MSMT-CSD of predicted_full (all scored volumes) over the brain mask with the input's responses: WM+GM+CSF
          (WM+CSF for single-shell settings). Voxelwise, so it equals score_v14's refit / refit_wm / refit_brain fODFs.
  fodf    ACC (l>=1 = paper ACC; also l>=0) + score_v14 peak metrics on the 25% WM sample
  fixel   fod2fixel (defaults) of the refit in WM vs ref fod2fixel: F1, false fixels / WM voxel, ang. error, frac r
          (WM and ref-crossing voxels); AFD: one global scale k = median(method/ref AFD) over matched WM fixels, AFD MAE
          relative = mean|AFD/k - ref| / mean ref over matched fixels, AFD r with misses = 0 (downstream/fixel_fd.py)
  tracking_fod  refit scaled to the reference median l0 in WM (ifod2_v14.scaled_fod) -> input of tracto/
  lobe2   lobe2_rec / lobe2_rec_weak on the tracked fODF (sharp_ho.py: ref 2nd lobe within 20 deg, every 3rd WM voxel)
  sweep   fod2fixel -fmls_peak_value sweep of the refit (WM false/vox, F1, fixel lobe-2 recall all / weak) and, for our
          models, the own_s0 + R1 readout with the amplitude-gate sweep (ho_eval.py THR / A_SWEEP)
  dti     FA / MD abs error vs the full-data DTI (dti_v14 tensor: measured b0 + predicted DW volumes of the b1000 shell;
          b3000 shell for single-shell settings, against a reference b0+b3000 tensor), brain and WM
  tissue  GM / CSF fraction abs error: fraction = l=0 term / (WM l0 + GM + CSF) of the refit vs the reference MSMT-CSD
Usage: score.py S SETTING METHOD [--steps a,b,...] [--force] [--nt 4]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
MP = ROOT / "midl_paper"
V14 = Path(__file__).resolve().parents[2] / "shared/needlet_v14"
BM = V14 / "b_midl"
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "evaluation"), str(V14), str(BM / "fiberscore"), str(BM / "final_eval/code")]
import dti_v14 as dti  # noqa: E402
import fe  # noqa: E402
import score_v14 as sv  # noqa: E402
from fixel_val_v14 import fixels, match, metrics  # noqa: E402
from score_B import extra  # noqa: E402

STEPS = ("signal", "refit", "fodf", "fixel", "tracking_fod", "lobe2", "sweep", "dti", "tissue")
THR = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4)            # ho_eval.py
A_SWEEP = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3)         # ho_eval.py
SINGLE_SHELL = {"ss3000": 3000, "ss1000": 1000}


@contextmanager
def locked(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _diag():
    """analyse() + CUT of heldout_r2b/code/fod_diag.py (the sharp_ho.py peak extractor), without its output mkdir."""
    code = (BM / "heldout_r2b/code/fod_diag.py").read_text().split("wm = np.asarray")[0]
    code = code.replace("O.mkdir(parents=True, exist_ok=True)", "")
    argv, sys.argv = sys.argv, ["fod_diag.py", "hcp_sub100610", "none"]
    g: dict = {"__name__": "fod_diag"}
    exec(code, g)
    sys.argv = argv
    return g["analyse"], g["CUT"]


def _pred_signal_mask(common: Path, S: str) -> Path:
    """signal_mask.nii.gz (mask_input_std AND b0 thresholds) AND the staged input mask, so voxels where no method
    predicts (outside the staged mask; identical for every setting) are never scored."""
    src = common / "signal_mask.nii.gz"
    stg = MP / "data" / S / "staged/sp6/mask.nii.gz"
    out = common / "signal_mask_pred.nii.gz"
    if not out.exists() or out.stat().st_mtime < max(src.stat().st_mtime, stg.stat().st_mtime):
        with locked(common / ".lock_smp"):
            img = nib.load(str(src))
            m = (img.get_fdata() > 0) & (nib.load(str(stg)).get_fdata() > 0)
            tmp = common / f"signal_mask_pred.{os.getpid()}.nii.gz"
            nib.save(nib.Nifti1Image(m.astype(np.uint8), img.affine), str(tmp))
            os.replace(tmp, out)
    return out


class Job:
    def __init__(self, S: str, T: str, M: str, nt: int, pred: Path | None):
        self.S, self.T, self.M, self.nt = S, T, M, nt
        os.environ["NT"] = str(nt)
        sv.NT = str(nt)
        dti.sv.NT = str(nt)
        self.R = ROOT / "data_v14" / S / "ref"
        self.P = pred or MP / "runs" / S / T / M
        self.W = MP / "eval/work" / S / T / M
        self.out = MP / "results" / S / T / M / "metrics.json"
        self.W.mkdir(parents=True, exist_ok=True)
        common = MP / "eval/work/score/common" / S
        smp = _pred_signal_mask(common, S)
        a = SimpleNamespace(subject=S, tag=T, layout="v14", data_dir=MP / "data" / S / "input" / T,
                            mask=self.R / "mask_input_std.nii.gz", ref_dir=self.R, ref_dwi_dir=None, ref_sh=None,
                            ref_shfit=None, wm_mask=self.R / "wm_mask_fa02.nii.gz", out_root=MP / "eval/work/score",
                            signal_mask=smp)
        self.c = sv.Ctx(a)
        self.mpath = self.R / "wm_mask_fa02.nii.gz"
        wimg = nib.load(str(self.mpath))
        self.wm = wimg.get_fdata() > 0
        self.aff = wimg.affine
        self.sm = nib.load(str(a.signal_mask)).get_fdata() > 0
        self.ss = SINGLE_SHELL.get(T)
        self.ours = (self.P / "fod_sh.nii.gz").exists() and (self.P / "s0.nii.gz").exists()
        self.res = json.loads(self.out.read_text()) if self.out.exists() else {}
        self.res.update({"subject": S, "setting": T, "method": M, "pred": str(self.P.resolve()), "kind": "ours" if self.ours else "baseline",
                         "scorer": "midl_paper/eval/score.py", "host": socket.gethostname()})
        self.res.setdefault("timing", {})
        self.Praw = self._raw_pred()

    # predicted_full in raw dir95 order (staged settings with excluded volumes are stored compactly)
    def _raw_pred(self) -> Path:
        p = self.P / "predicted_full.nii.gz"
        n = nib.load(str(p)).shape[-1]
        need = int(self.c.SC.max()) + 1
        if n >= need:
            return self.P
        d = self.W / "pred_raw"
        q = d / "predicted_full.nii.gz"
        if not q.exists() or q.stat().st_mtime < p.stat().st_mtime:
            d.mkdir(parents=True, exist_ok=True)
            raw = [int(x) for x in (MP / "data" / self.S / "staged" / self.T / "raw_index.txt").read_text().strip().split(",")]
            assert len(raw) == n, (len(raw), n)
            img = nib.load(str(p))
            a = np.asarray(img.dataobj, dtype=np.float32)
            full = np.zeros(a.shape[:3] + (max(raw) + 1,), np.float32)
            full[..., raw] = a
            sv.save_like(full, img, q)
        return d

    def save(self):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.res, indent=1))
        os.replace(tmp, self.out)

    # ---------------------------------------------------------------- signal
    def signal(self):
        from skimage.metrics import structural_similarity as ssim
        c = self.c
        res, _ = sv.score_signal(c, self.Praw, True)
        data = np.asarray(nib.load(str(c.dwi)).dataobj, dtype=np.float32)
        pred = sv.load_pred(c, self.Praw, data.shape)
        b0m_vol = np.maximum(data[..., c.b0].mean(-1), 50.0)
        bm = self.sm
        wm = self.wm & bm
        C = c.ref_sh(bm)
        g = sv.load_b(c.dwi.parent / "measured_full.b")[:, :3]
        sl = tuple(slice(i.min(), i.max() + 1) for i in np.nonzero(bm))
        wm_in_bm = wm[bm]
        shells = sv.shell_of(c.bval)
        out = {}
        for s in sorted(set(shells[c.test]) - {0}):
            cols = c.test[shells[c.test] == s]
            G = np.maximum(data[..., cols] / b0m_vol[..., None], 0)
            Pv = np.maximum(pred[..., cols] / b0m_vol[..., None], 0)
            B, _ = sv.sh_basis(g[cols], "tournier07")
            Y = C[int(s)].astype(np.float64) @ B.T
            r = dict(res["per_shell"][str(int(s))])
            for mn, m, sub in (("brain", bm, slice(None)), ("wm", wm, wm_in_bm)):
                Gm, Pm = G[m].astype(np.float64), Pv[m].astype(np.float64)
                r[f"nrmse_{mn}"] = float(np.sqrt(((Pm - Gm) ** 2).sum() / (Gm ** 2).sum()))
                Ym = Y[sub]
                r[f"nrmse_nf_{mn}"] = float(np.sqrt(((Pm - Ym) ** 2).sum() / (Ym ** 2).sum()))
            sb, sw = [], []
            for k in range(len(cols)):
                gv = np.clip(G[..., k][sl], 0, 1) * bm[sl]
                pv = np.clip(Pv[..., k][sl], 0, 1) * bm[sl]
                _, smap = ssim(gv, pv, data_range=1.0, full=True)
                sb.append(float(smap[bm[sl]].mean()))
                sw.append(float(smap[wm[sl]].mean()))
            r["ssim_brain"], r["ssim_wm"] = float(np.mean(sb)), float(np.mean(sw))
            out[str(int(s))] = r
        res["per_shell"] = out
        res["ssim_definition"] = "skimage 3D SSIM (7^3 window, data_range 1) of attenuation clipped [0,1], zero outside brain; map mean in mask; mean over test volumes"
        self.res["signal"] = res

    # ---------------------------------------------------------------- refit (brain)
    def refit_dir(self) -> Path:
        return self.W / "refit_brain"

    def refit(self):
        c, d = self.c, self.refit_dir()
        for f in ("fod.nii.gz", "gm.nii.gz", "csf.nii.gz", "src.json"):
            (d / f).unlink(missing_ok=True)
        tmp = d / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        r = c.resp()
        sv.make_full_pred(c, self.Praw, tmp / "pred.nii", False)
        sv.sh(["mrconvert", tmp / "pred.nii", tmp / "dwi.mif", "-fslgrad", c.bvec_f, c.bval_f, "-coord", "3",
               ",".join(map(str, c.SC)), "-quiet", "-force"])
        tissues = ("wm", "csf") if self.ss else ("wm", "gm", "csf")
        args = []
        for t in tissues:
            args += [r / f"{t}.txt", tmp / f"{t}.mif"]
        sv.sh(["dwi2fod", "msmt_csd", tmp / "dwi.mif", *args, "-lmax", ",".join(["8"] + ["0"] * (len(tissues) - 1)),
               "-mask", c.mask, "-quiet", "-force", "-nthreads", sv.NT])
        for t in tissues:
            sv.sh(["mrconvert", tmp / f"{t}.mif", tmp / f"{t}.nii", "-quiet", "-force"])
        sv.copy_mrtrix(tmp / "wm.nii", d / "fod.nii.gz")
        for t in tissues[1:]:
            img = nib.load(str(tmp / f"{t}.nii"))
            nib.save(nib.Nifti1Image(np.asarray(img.dataobj, np.float32), img.affine), str(d / f"{t}.nii.gz"))
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()
        (d / "src.json").write_text(json.dumps({"pred": str(self.Praw), "resp": str(r), "tissues": tissues,
                                                "mask": str(c.mask), "volumes": c.SC.tolist()}))
        self.res["refit"] = {"dir": str(d), "tissues": list(tissues), "resp": str(r)}

    # ---------------------------------------------------------------- fODF ACC
    def fodf(self):
        c = self.c
        fod = self.refit_dir() / "fod.nii.gz"
        sel = c.sel()
        cc = c.cc(sel)
        pk = sv.peaks_of(c, fod)
        rf, rp = c.ref_peaks("msmt")
        r, _ = sv.score_fod(rf, rp, fod, pk, sel, cc)
        g = np.asarray(nib.load(str(rf)).dataobj, np.float32)[sel][:, :45]
        m = np.asarray(nib.load(str(fod)).dataobj, np.float32)[sel][:, :45]
        na, nb = np.linalg.norm(g, axis=1), np.linalg.norm(m, axis=1)
        acc0 = np.where((na > 1e-8) & (nb > 1e-8), (g * m).sum(1) / np.maximum(na * nb, 1e-12), np.nan)
        r["acc_l1"] = r["acc"]
        r["acc_l0"] = float(np.nanmean(acc0))
        r["region"] = "25% WM sample (ref FA > 0.2), score_v14 SAMPLE_SEED"
        self.res["fodf"] = r

    # ---------------------------------------------------------------- fixels
    def ref_fixels(self) -> dict:
        rc = BM / "fiberscore/work" / self.S / "ref_fixels"
        if not (rc / ".strides_ok").exists():
            rc = MP / "eval/work/ref_fixels" / self.S
        with locked(MP / "eval/work/ref_fixels" / f".lock_{self.S}"):
            return fixels(self.R / "fod/wmfod.nii.gz", self.mpath, rc)

    @staticmethod
    def afd_metrics(ref: dict, met: dict, sel: np.ndarray) -> dict:
        rv, mv = ref["afd"][sel] > 0, met["afd"][sel] > 0
        mi, _ = match(ref["dirs"][sel], rv, met["dirs"][sel], mv)
        vi, fi = np.nonzero(mi >= 0)
        r = ref["afd"][sel][vi, fi]
        m = met["afd"][sel][vi, mi[vi, fi]]
        k = float(np.median(m / np.maximum(r, 1e-12)))
        full = np.zeros(rv.shape, np.float32)
        full[vi, fi] = m / k
        rr = ref["afd"][sel][rv]
        return {"k_scale": k, "afd_mae_rel": float(np.abs(m / k - r).mean() / r.mean()),
                "afd_r_matched": float(np.corrcoef(m, r)[0, 1]), "afd_r_with_misses": float(np.corrcoef(full[rv], rr)[0, 1]),
                "n_matched": int(len(r))}

    def fixel(self):
        ref = self.ref_fixels()
        fod = self.refit_dir() / "fod.nii.gz"
        met = fixels(fod, self.mpath, self.W / "f2f_refit_default")
        cross = ref["count"] >= 2
        out = {"readout": "refit + fod2fixel (MRtrix defaults) over ref FA>0.2 WM; ref = ref wmfod + fod2fixel; match <= 25 deg"}
        for reg, sel in (("wm", np.ones_like(cross)), ("crossing", cross)):
            m = metrics(ref, met, sel)
            m.update(extra(ref, met, sel))
            m["afd"] = self.afd_metrics(ref, met, sel)
            out[reg] = m
        own = self.P / "wmfod.nii.gz"
        if not self.ours and own.exists():   # a baseline's own fODF (MRtrix units), read out the same way
            mo = fixels(own, self.mpath, self.W / "f2f_own_default")
            o = metrics(ref, mo, np.ones_like(cross))
            o.update(extra(ref, mo, np.ones_like(cross)))
            out["own_wmfod_wm"] = o
        self.res["fixel"] = out

    # ---------------------------------------------------------------- tracked fODF + lobe2_rec
    def tracking_fod(self):
        src = self.refit_dir() / "fod.nii.gz"
        out = self.W / "fod_tracking.nii"
        r0 = np.asarray(nib.load(str(self.R / "fod/wmfod.nii.gz")).dataobj, np.float32)[..., 0][self.wm]
        img = nib.load(str(src))
        a = np.asarray(img.dataobj, np.float32)
        k = float(np.median(r0) / np.median(a[..., 0][self.wm]))
        nib.save(nib.Nifti1Image(np.nan_to_num(a * k), img.affine), str(out))
        self.res["tracking_fod"] = {"path": str(out), "scale_k": k, "rule": "scale_fod.py: median l0 in ref FA>0.2 = ref's"}

    def sharp_ref(self, analyse, CUT) -> dict:
        cache = MP / "eval/work" / self.S / "sharpref.npz"
        with locked(cache.with_suffix(".lock")):
            if not cache.exists():
                vox = np.flatnonzero(self.wm.ravel())[::3]
                a = np.nan_to_num(np.asarray(nib.load(str(self.R / "fod/wmfod.nii.gz")).dataobj, np.float32).reshape(-1, 45)[vox])
                ref = analyse(a)
                d0 = np.nan_to_num(ref["dirs"])
                sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", d0[:, 0], d0[:, 1])), 0, 1)))
                cross = (ref["amps"][:, 1] > CUT) & (sep > 30)
                weak = (ref["amps"][cross, 1] / np.maximum(ref["amps"][cross, 0], 1e-6)) < 0.4
                tmp = cache.with_suffix(f".{os.getpid()}.npz")
                np.savez(tmp, cross=cross, weak=weak, rdirs=d0[:, :2].astype(np.float32), ramps=ref["amps"])
                os.replace(tmp, cache)
        return dict(np.load(cache))

    def lobe2(self):
        analyse, CUT = _diag()
        sref = self.sharp_ref(analyse, CUT)
        vox = np.flatnonzero(self.wm.ravel())[::3]
        a = np.nan_to_num(np.asarray(nib.load(str(self.W / "fod_tracking.nii")).dataobj, np.float32).reshape(-1, 45)[vox])
        r = analyse(a)
        cross, weak, rd = sref["cross"], sref["weak"], sref["rdirs"][sref["cross"]]
        xd, ok = np.nan_to_num(r["dirs"][cross]), r["amps"][cross] > CUT
        a1 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 0])), 0, 1))), 90)
        a2 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 1])), 0, 1))), 90)
        got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
        self.res["lobe2"] = {"lobe2_rec": float(got.mean()), "lobe2_rec_weak": float(got[weak].mean()),
                             "n_cross": int(cross.sum()), "n_weak": int(weak.sum()),
                             "cross_ge2_lobes": float(((r["amps"] > CUT).sum(1) >= 2)[cross].mean()),
                             "n_lobes_mean": float((r["amps"] > CUT).sum(1).mean()),
                             "definition": "sharp_ho.py on the tracked fODF (fod_tracking.nii), lobes > 0.1, every 3rd WM voxel"}

    # ---------------------------------------------------------------- cutoff sweep (ho_eval.py)
    def sweep(self):
        analyse, CUT = _diag()
        sref = self.sharp_ref(analyse, CUT)
        ref = self.ref_fixels()
        m = self.wm
        idx = np.arange(int(m.sum()))[::3]
        assert len(sref["cross"]) == len(idx)

        def rec2(met):
            cross, weak, rd = sref["cross"], sref["weak"], sref["rdirs"][sref["cross"]]
            xd, ok = met["dirs"][idx][cross], met["afd"][idx][cross] > 0
            a1 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 0])), 0, 1))), 90)
            a2 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 1])), 0, 1))), 90)
            got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
            return float(got.mean()), float(got[weak].mean())

        def point(met):
            s = fe.score(ref, met)
            r2, r2w = rec2(met)
            return {"wm_false": s["wm"]["method_false_fixels_per_vox"], "f1": s["wm"]["fixel_f1"],
                    "cross_false": s["crossing"]["method_false_fixels_per_vox"], "lobe2_rec": r2, "lobe2_rec_weak": r2w}

        def curve(pts, key, vals):
            return {key: list(vals), **{k: [p[k] for p in pts] for k in pts[0]}}

        fod = self.refit_dir() / "fod.nii.gz"
        pts = [point(fe.f2f(fod, self.mpath, m, self.W / "f2f_sweep", t, self.nt)) for t in THR]
        out = {"refit_f2f": curve(pts, "fmls_peak_value", THR)}
        if self.ours:
            resp = BM / "idea2/eval_fixel/common" / self.S / "sp6/resp_bt/wm.txt"
            if self.T != "sp6" or not resp.exists():
                resp = self.c.resp() / "wm.txt"
            own = fe.build_own_s0(self.P, resp, self.S, self.W / "own_s0.nii.gz")
            z = fe.decompose(own, m, self.W / "dec_own_s0.npz")
            pts = [point(fe.rule_met(z, self.aff, 0.1, a)) for a in A_SWEEP]
            out["own_R1"] = curve(pts, "amp_gate", A_SWEEP)
            out["own_R1"]["readout"] = "own_s0 (resp b0 row " + str(resp) + ") + decomp K3/it10/ref1 + R1 (45:avg, r 0.1, amp gate a)"
            out["own_R1_default"] = {k: v[A_SWEEP.index(0.1)] for k, v in out["own_R1"].items() if isinstance(v, list)}
        self.res["sweep"] = out

    # ---------------------------------------------------------------- DTI
    def dti(self):
        c = self.c
        shell = self.ss or 1000
        pick = lambda b, pool: np.array([i for i in pool if b[i] < 50 or abs(b[i] - shell) < 100])  # noqa: E731
        rd = c.common / ("ref_dti_floor" if shell == 1000 else f"ref_dti_floor_b{shell}")
        with sv.locked(c.common / ".lock_dti"):
            if not (rd / "v1.nii.gz").exists():
                rdw, rbval, rbvec = c.ref_dwi
                rb = np.loadtxt(rbval)
                dti.tensor(rdw, rbvec, rbval, pick(rb, np.arange(len(rb))), c.mask, rd)
        w = self.W / "dti"
        img = nib.load(str(c.dwi))
        a = np.asarray(img.dataobj, dtype=np.float32)
        p = sv.load_pred(c, self.Praw, a.shape)
        dw = np.setdiff1d(c.SC, c.b0)
        a[..., dw] = p[..., dw]
        w.mkdir(parents=True, exist_ok=True)
        sv.save_like(a, img, w / "pred.nii")
        del a, p
        dti.tensor(w / "pred.nii", c.bvec_f, c.bval_f, pick(c.bval, c.SC), c.mask, w)
        (w / "pred.nii").unlink()
        out = {"shell": shell, "ref_dti": str(rd), "compare_wm": dti.compare(rd, w, self.wm & self.sm)}
        for k in ("fa", "md"):
            A = nib.load(str(rd / f"{k}.nii.gz")).get_fdata()
            B = nib.load(str(w / f"{k}.nii.gz")).get_fdata()
            for mn, msk in (("brain", self.sm), ("wm", self.wm & self.sm)):
                d = np.abs(B[msk] - A[msk])
                out[f"{k}_mae_{mn}"] = float(np.nanmean(d))
        self.res["dti"] = out

    # ---------------------------------------------------------------- tissue fractions
    def tissue(self):
        def frac(wm0, gm, csf):
            tot = wm0 + gm + csf
            ok = tot > 1e-6
            return {k: np.where(ok, v / np.where(ok, tot, 1), np.nan) for k, v in (("wm", wm0), ("gm", gm), ("csf", csf))}
        ld = lambda p: np.squeeze(np.asarray(nib.load(str(p)).dataobj, np.float32))  # noqa: E731
        F = self.R / "fod"
        rf = frac(np.clip(ld(F / "wmfod.nii.gz")[..., 0], 0, None), np.clip(ld(F / "gm.nii.gz"), 0, None), np.clip(ld(F / "csf.nii.gz"), 0, None))
        d = self.refit_dir()
        zero = np.zeros(self.wm.shape, np.float32)
        mf = frac(np.clip(ld(d / "fod.nii.gz")[..., 0], 0, None),
                  np.clip(ld(d / "gm.nii.gz"), 0, None) if (d / "gm.nii.gz").exists() else zero,
                  np.clip(ld(d / "csf.nii.gz"), 0, None))
        out = {"definition": "fraction = l=0 coefficient / (WM l0 + GM + CSF), refit vs reference MSMT-CSD",
               "tissues": self.res.get("refit", {}).get("tissues")}
        for t in ("gm", "csf"):
            if t == "gm" and self.ss:
                continue
            for mn, msk in (("brain", self.sm), ("wm", self.wm & self.sm)):
                out[f"{t}_frac_mae_{mn}"] = float(np.nanmean(np.abs(mf[t][msk] - rf[t][msk])))
        self.res["tissue"] = out

    # ---------------------------------------------------------------- summary row
    def summary(self):
        r, s = self.res, {}
        g = lambda *ks: _get(r, ks)  # noqa: E731
        s["acc"] = g("fodf", "acc_l1")
        s["acc_l0"] = g("fodf", "acc_l0")
        s["f1"] = g("fixel", "wm", "fixel_f1")
        s["wm_false"] = g("fixel", "wm", "method_false_fixels_per_vox")
        s["cross_false"] = g("fixel", "crossing", "method_false_fixels_per_vox")
        s["ang_err"] = g("fixel", "wm", "ang_err_mean")
        s["frac_r"] = g("fixel", "wm", "frac_r")
        s["afd_mae_rel"] = g("fixel", "wm", "afd", "afd_mae_rel")
        s["afd_r"] = g("fixel", "wm", "afd", "afd_r_with_misses")
        s["lobe2_rec"] = g("lobe2", "lobe2_rec")
        s["lobe2_rec_weak"] = g("lobe2", "lobe2_rec_weak")
        for k in ("fa_mae_wm", "md_mae_wm", "fa_mae_brain", "md_mae_brain"):
            s[k] = g("dti", k)
        for k in ("gm_frac_mae_brain", "csf_frac_mae_brain"):
            s[k] = g("tissue", k)
        for b, v in (g("signal", "per_shell") or {}).items():
            s[f"nrmse_b{b}"] = v.get("nrmse_brain")
            s[f"nrmse_nf_b{b}"] = v.get("nrmse_nf_brain")
            s[f"ssim_b{b}"] = v.get("ssim_brain")
            s[f"nrmse_wm_b{b}"] = v.get("nrmse_wm")
        if g("sweep", "own_R1_default"):
            s["own_f1"] = g("sweep", "own_R1_default", "f1")
            s["own_false"] = g("sweep", "own_R1_default", "wm_false")
        r["summary"] = s


def _get(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject")
    ap.add_argument("setting")
    ap.add_argument("method")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nt", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.nt)
    j = Job(a.subject, a.setting, a.method, a.nt, a.pred)
    want = a.steps.split(",")
    for st in STEPS:
        if st not in want:
            continue
        done = st in j.res and not a.force
        if st == "refit":
            done = (j.refit_dir() / "fod.nii.gz").exists() and not a.force and "refit" in j.res
        if st == "tracking_fod":
            done = done and (j.W / "fod_tracking.nii").exists()
        if done:
            continue
        t0 = time.time()
        getattr(j, st)()
        j.res["timing"][st] = round(time.time() - t0, 1)
        j.summary()
        j.save()
        print(f"{a.subject} {a.setting} {a.method} {st} done ({j.res['timing'][st]:.0f}s)", flush=True)
    j.summary()
    fx, sw = _get(j.res, ("fixel", "wm", "method_false_fixels_per_vox")), _get(j.res, ("sweep", "refit_f2f"))
    if fx is not None and sw is not None:
        v = sw["wm_false"][list(sw["fmls_peak_value"]).index(0.1)]
        j.res["checks"] = {"wm_false_fixel_eq_sweep01": abs(fx - v) < 1e-9, "fixel": fx, "sweep01": v}
    j.save()
    if j.res.get("checks", {}).get("wm_false_fixel_eq_sweep01") is False:
        raise SystemExit(f"{a.subject} {a.setting} {a.method}: INCONSISTENT fixel wm_false {fx} vs sweep@0.1 {v} (stale cache?)")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in j.res["summary"].items()}))


if __name__ == "__main__":
    main()
