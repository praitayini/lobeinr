"""Phase-2 scorer: the paper's eval/score.py on the hcp_topup data (midl_paper/eval/score.py with the data root swapped,
phase 1) imported unchanged, with one step replaced and one added:
  sweep  the paper's 11 fod2fixel thresholds (score.py THR) on the refit, scored against the full reference with the
         paper's rules (false fixels / WM voxel, F1, crossing false, lobe2_rec all / weak = score.py sweep.rec2) PLUS angle
         bins (30-45, 45-60, >=60; weak and strong) and, when the subject has a consensus reference, recall over consensus
         crossings ("cons ..."), consensus-only false fixels and neutral fixels -- the rules of the held-out
         experiment's score_ho.py sweep() (which reproduced the paper's sweep and the consensus reference at |diff| = 0). The paper keys
         (fmls_peak_value, wm_false, f1, cross_false, lobe2_rec, lobe2_rec_weak) are unchanged; for our models the paper's
         own_s0 + R1 readout sweep is kept as in score.py.
  lsn    learned sigma / weight per b-value group at the last epoch (train/lsn.jsonl of the a2 / a2ll arms).
Consensus reference: phase2/consensus/results/fixels/<S> (code/consensus_prep.py, B-only / C-only halves of the new data).
Usage: score_p2.py S T RUN [--steps ...] [--force] [--nt 4]   (default steps = score.py STEPS + lsn)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

MPR = Path(os.environ["MP"])
spec = importlib.util.spec_from_file_location("score", Path(__file__).resolve().parent / "score.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
fe = base.fe
THR = base.THR
BINS = {"30-45": (30, 45), "45-60": (45, 60), ">=60": (60, 90.1)}
CONS = MPR / "phase2/consensus/results/fixels"


def load_consensus(S: str, nwm: int, maxf: int):
    d = CONS / S
    if not (d / "crossings.npz").exists():
        return None
    z = dict(np.load(d / "fixels_F.npz"))
    cnt = z["count"].astype(int)
    assert len(cnt) == nwm and cnt.max() <= maxf
    dirs = np.zeros((nwm, maxf, 3), np.float32)
    afd = np.zeros((nwm, maxf), np.float32)
    cons = np.zeros((nwm, maxf), bool)
    col = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    row = np.repeat(np.arange(nwm), cnt)
    dirs[row, col], afd[row, col], cons[row, col] = z["dirs"], z["afd"], z["consensus"]
    x = dict(np.load(d / "crossings.npz"))
    return {"dirs": dirs, "afd": afd, "cons": cons, "ccross": x["ccross"], "sep": x["sep"]}


def angles(xd, ok, u):
    return np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, u)), 0, 1))), 90.0)


class Job(base.Job):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.res["scorer"] = "phase2/code/score_p2.py (hcp_topup midl_paper/eval/score.py imported unchanged; sweep = paper sweep + angle bins + consensus)"

    def sweep(self):
        analyse, CUT = base._diag()
        sref = self.sharp_ref(analyse, CUT)
        ref = self.ref_fixels()
        m = self.wm
        nwm = int(m.sum())
        idx = np.arange(nwm)[::3]
        assert len(sref["cross"]) == len(idx)
        cross, weak, rd = sref["cross"], sref["weak"], sref["rdirs"][sref["cross"]]
        sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", rd[:, 0], rd[:, 1])), 0, 1)))
        cls = {"all crossings": np.ones_like(weak), "weak all": weak.copy()}
        for k, (lo, hi) in BINS.items():
            b = (sep >= lo) & (sep < hi)
            cls[f"weak {k}"], cls[f"strong {k}"] = weak & b, ~weak & b
        cons = load_consensus(self.S, nwm, ref["dirs"].shape[1])
        if cons is not None:
            assert np.array_equal(cons["afd"] > 0, ref["afd"] > 0) and np.allclose(cons["dirs"], ref["dirs"])
            assert np.allclose(cons["sep"], sep, atol=1e-4)
            Fv, Fc = ref["afd"] > 0, cons["cons"]
            o = np.argsort(-np.where(Fc, ref["afd"], 0), 1, kind="stable")
            Fc_dirs = np.take_along_axis(np.where(Fc[..., None], ref["dirs"], 0), o[..., None], 1)
            Fc_v = np.take_along_axis(Fc, o, 1)
        fod = self.refit_dir() / "fod.nii.gz"
        pts = []
        for t in THR:
            met = fe.f2f(fod, self.mpath, m, self.W / "f2f_sweep", t, self.nt)
            s = fe.score(ref, met)
            mv = met["afd"] > 0
            xd, ok = met["dirs"][idx][cross], mv[idx][cross]
            a1, a2 = angles(xd, ok, rd[:, 0]), angles(xd, ok, rd[:, 1])
            got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
            p = {"wm_false": s["wm"]["method_false_fixels_per_vox"], "f1": s["wm"]["fixel_f1"],
                 "cross_false": s["crossing"]["method_false_fixels_per_vox"],
                 "lobe2_rec": float(got.mean()), "lobe2_rec_weak": float(got[weak].mean())}
            for k, sel in cls.items():
                p[f"orig {k}"] = float(got[sel].mean()) if sel.any() else None
            if cons is not None:
                mi, _ = base.match(ref["dirs"], Fv, met["dirs"], mv)
                matched = mi >= 0
                p["neutral_per_vox"] = float((matched & ~Fc).sum() / nwm)
                p["true_consensus_per_vox"] = float((matched & Fc).sum() / nwm)
                mi_s, _ = base.match(Fc_dirs, Fc_v, met["dirs"], mv)
                p["wm_false_consensus_only_ref"] = float((mv.sum(1) - (mi_s >= 0).sum(1)).mean())
                for k, sel in cls.items():
                    cs = sel & cons["ccross"]
                    p[f"cons {k}"] = float(got[cs].mean()) if cs.any() else None
            pts.append(p)
            print(self.S, self.T, self.M, "thr", t, f"false {p['wm_false']:.4f} weak {p['lobe2_rec_weak']:.4f}", flush=True)
        out = {"refit_f2f": {"fmls_peak_value": list(THR), **{k: [p[k] for p in pts] for k in pts[0]}},
               "n_cross": int(cross.sum()), "n_weak": int(weak.sum()),
               "n_cons_weak": int((weak & cons["ccross"]).sum()) if cons is not None else None, "consensus": cons is not None}
        if self.ours:
            A = base.A_SWEEP
            resp = self.c.resp() / "wm.txt"
            own = fe.build_own_s0(self.P, resp, self.S, self.W / "own_s0.nii.gz")
            z = fe.decompose(own, m, self.W / "dec_own_s0.npz")

            def point(met):
                s = fe.score(ref, met)
                xd, ok = met["dirs"][idx][cross], (met["afd"] > 0)[idx][cross]
                a1, a2 = angles(xd, ok, rd[:, 0]), angles(xd, ok, rd[:, 1])
                got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
                return {"wm_false": s["wm"]["method_false_fixels_per_vox"], "f1": s["wm"]["fixel_f1"],
                        "cross_false": s["crossing"]["method_false_fixels_per_vox"], "lobe2_rec": float(got.mean()),
                        "lobe2_rec_weak": float(got[weak].mean())}
            q = [point(fe.rule_met(z, self.aff, 0.1, a)) for a in A]
            out["own_R1"] = {"amp_gate": list(A), **{k: [p[k] for p in q] for k in q[0]}}
            out["own_R1"]["readout"] = "own_s0 (resp b0 row " + str(resp) + ") + decomp K3/it10/ref1 + R1 (45:avg, r 0.1, amp gate a)"
            out["own_R1_default"] = {k: v[A.index(0.1)] for k, v in out["own_R1"].items() if isinstance(v, list)}
        self.res["sweep"] = out

    def dti(self):
        """score.py dti(), plus a record of the input b0 labels used (phase 1 relabelled b<50 -> exactly 0 on 2026-12-05,
        commit 2dcb429; runs scored before that are re-run, flag "b0_fixed")."""
        super().dti()
        b = np.loadtxt(self.c.bval_f)
        self.res["dti"]["input_b0_bvals"] = sorted(set(float(x) for x in b[b < 50]))
        self.res["dti"]["b0_fixed"] = bool(np.all(b[b < 50] == 0))

    def _own(self):
        import nibabel as nib
        return np.asarray(nib.load(str(MPR / "data" / self.S / "staged" / self.T / "mask.nii.gz")).dataobj) > 0

    def signal_ownmask(self):
        """score.py signal() again (all of it: PSNR, NLL, NRMSE, noise-free NRMSE, SSIM, n_vox) with the signal mask also
        restricted to this setting's own staged mask (the voxels where its methods predict). Differs from signal() only when
        the setting's input mask is not the sp6 mask (ss1000: own PreQual chain + own dwi2mask). Stored under
        "signal_ownmask"; "signal" (the paper definition) is unchanged."""
        import nibabel as nib
        own = self._own()
        m = self.sm & own
        f = self.W / "signal_mask_own.nii.gz"
        ref = nib.load(str(MPR / "data" / self.S / "staged" / self.T / "mask.nii.gz"))
        nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine), str(f))
        keep_sm, keep_sig, keep_path = self.sm, self.res.get("signal"), self.c.signal_mask
        self.sm, self.c.signal_mask = m, f
        try:
            self.signal()
            out = self.res["signal"]
        finally:
            self.sm, self.c.signal_mask = keep_sm, keep_path
            if keep_sig is None:
                self.res.pop("signal", None)
            else:
                self.res["signal"] = keep_sig
        out.update({"mask": "signal_mask_pred AND data/<S>/staged/<T>/mask.nii.gz", "n_vox_removed": int((keep_sm & ~own).sum()), "version": 2})
        self.res["signal_ownmask"] = out
        so = self.res.setdefault("summary_ownmask", {})
        for b, v in out.get("per_shell", {}).items():
            so[f"nrmse_b{b}"] = v.get("nrmse_brain")
            so[f"ssim_b{b}"] = v.get("ssim_brain")
            so[f"nrmse_nf_b{b}"] = v.get("nrmse_nf_brain")
            so[f"psnr_b{b}"] = v.get("psnr")

    def dti_ownmask(self):
        """score.py dti() error summaries recomputed on the existing maps (eval/work/<S>/<T>/<M>/dti) inside the masks AND the
        setting's own staged mask. Stored under "dti_ownmask"."""
        import nibabel as nib
        dt = base.dti
        own = self._own()
        rd, w = Path(self.res["dti"]["ref_dti"]), self.W / "dti"
        out = {"compare_wm": dt.compare(rd, w, self.wm & self.sm & own), "mask": "AND data/<S>/staged/<T>/mask.nii.gz"}
        for k in ("fa", "md"):
            A = nib.load(str(rd / f"{k}.nii.gz")).get_fdata()
            B = nib.load(str(w / f"{k}.nii.gz")).get_fdata()
            for mn, msk in (("brain", self.sm & own), ("wm", self.wm & self.sm & own)):
                out[f"{k}_mae_{mn}"] = float(np.nanmean(np.abs(B[msk] - A[msk])))
                self.res.setdefault("summary_ownmask", {})[f"{k}_mae_{mn}"] = out[f"{k}_mae_{mn}"]
        self.res["dti_ownmask"] = out

    def fixel_ownmask(self):
        """score.py fixel() metrics at fod2fixel defaults restricted to the reference WM voxels inside the setting's own
        staged mask (same reference fixels and refit; cached method fixels re-read). Stored under "fixel_ownmask"."""
        ref = self.ref_fixels()
        met = base.fixels(self.refit_dir() / "fod.nii.gz", self.mpath, self.W / "f2f_refit_default")
        inside = self._own()[self.wm]
        cross = ref["count"] >= 2
        out = {"n_wm_vox": int(inside.sum()), "n_wm_vox_removed": int((~inside).sum())}
        for reg, sel in (("wm", inside), ("crossing", cross & inside)):
            m = base.metrics(ref, met, sel)
            m.update(base.extra(ref, met, sel))
            m["afd"] = self.afd_metrics(ref, met, sel)
            out[reg] = m
        self.res["fixel_ownmask"] = out
        so = self.res.setdefault("summary_ownmask", {})
        so["f1"] = out["wm"]["fixel_f1"]
        so["wm_false"] = out["wm"]["method_false_fixels_per_vox"]
        so["ang_err"] = out["wm"].get("ang_err_mean")

    def lsn(self):
        p = self.P / "train/lsn.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            self.res["lsn"] = rows[-1] if rows else None
        else:
            self.res["lsn"] = None


STEPS = tuple(base.STEPS) + ("lsn", "signal_ownmask", "dti_ownmask", "fixel_ownmask")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("setting")
    ap.add_argument("method")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--nt", type=int, default=4)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.nt)
    j = Job(a.subject, a.setting, a.method, a.nt, None)
    want = a.steps.split(",")
    ran = set()
    for st in STEPS:
        if st not in want:
            continue
        done = st in j.res and not a.force
        if st == "refit":
            done = (j.refit_dir() / "fod.nii.gz").exists() and not a.force and "refit" in j.res
        if st == "tracking_fod":
            done = done and (j.W / "fod_tracking.nii").exists()
        if st == "sweep":
            done = done and "orig weak all" in j.res["sweep"].get("refit_f2f", {})
        if st.endswith("_ownmask") and a.setting == "sp6":
            continue
        if st == "signal_ownmask" and j.res.get(st, {}).get("version") != 2:
            done = False
        if st == "dti" and not j.res.get("dti", {}).get("b0_fixed"):
            done = False
        if st == "dti_ownmask" and "dti" in ran:
            done = False
        if done:
            continue
        t0 = time.time()
        getattr(j, st)()
        ran.add(st)
        j.res["timing"][st] = round(time.time() - t0, 1)
        j.summary()
        j.save()
        print(f"{a.subject} {a.setting} {a.method} {st} done ({j.res['timing'][st]:.0f}s)", flush=True)
    j.summary()
    fx, sw = base._get(j.res, ("fixel", "wm", "method_false_fixels_per_vox")), base._get(j.res, ("sweep", "refit_f2f"))
    if fx is not None and sw is not None:
        v = sw["wm_false"][list(sw["fmls_peak_value"]).index(0.1)]
        j.res["checks"] = {"wm_false_fixel_eq_sweep01": abs(fx - v) < 1e-9, "fixel": fx, "sweep01": v}
    j.save()
    import shutil
    shutil.rmtree(j.W / "f2f_sweep", ignore_errors=True)
    if j.res.get("checks", {}).get("wm_false_fixel_eq_sweep01") is False:
        raise SystemExit(f"INCONSISTENT fixel wm_false {fx} vs sweep@0.1 {v}")
    (j.out.parent / "DONE").write_text(time.strftime("%F %T") + "\n")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in j.res["summary"].items()}))


if __name__ == "__main__":
    main()
