"""ACT QC for one subject: numbers (logged in act_qc.json, NOT a gate since the user decision of 2026-12-06) and the
5tt_coreg / GMWMI overlay on the reference b0 and FA (act_overlay.png) for the VISUAL QC. Usage: act_qc.py <act dir> <ref dir>"""
import json, sys
import nibabel as nib, numpy as np
O, R = sys.argv[1], sys.argv[2]
t = nib.load(f"{O}/5tt_on_ref.nii.gz").get_fdata()
wm = nib.load(f"{R}/wm_mask_fa02.nii.gz").get_fdata() > 0
br = nib.load(f"{R}/mask_input_std.nii.gz").get_fdata() > 0
w5 = t[..., 2] > 0.5
d = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum()))
fa = np.nan_to_num(nib.load(f"{R}/dti/fa.nii.gz").get_fdata())   # ref FA has NaN where b0 = 0 (FOV edge)
q = {"dice_5ttWM_vs_refFA02WM": d(w5, wm), "dice_5tt_tissue_vs_ref_brainmask": d(t[..., :4].sum(-1) > 0.5, br),
     "refWM_voxels_with_5ttWM_gt_0.5": float((w5 & wm).sum() / wm.sum()), "5ttWM_voxels_with_refFA_gt_0.2": float((w5 & wm).sum() / w5.sum()),
     "mean_FA_in_5ttWM": float(fa[w5].mean()), "mean_FA_in_5ttGM": float(fa[t[..., 0] > 0.5].mean()), "n_nan_refFA_in_mask": int(np.isnan(nib.load(f"{R}/dti/fa.nii.gz").get_fdata()[br]).sum()),
     "registration": "flirt -dof 6 (corratio), ref mean b0 (masked) -> T1w_acpc_dc_restore_brain"}
json.dump(q, open(f"{O}/act_qc.json", "w"), indent=1)
print(q)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b0 = np.nan_to_num(nib.load(f"{R}/b0_mean.nii.gz").get_fdata())
c = [int(x) for x in np.array(np.nonzero(br)).mean(1)]
fig, axs = plt.subplots(2, 3, figsize=(12, 8))
for row, (bg, name) in enumerate(((b0, "ref mean b0"), (fa, "ref FA"))):
    for k in range(3):
        sl = [slice(None)] * 3; sl[k] = c[k]; sl = tuple(sl)
        ax = axs[row, k]
        ax.imshow(np.rot90(bg[sl]), cmap="gray", vmax=np.percentile(bg[br], 99.5))
        ov = np.zeros(t[sl].shape[:2] + (4,))
        ov[..., 0] = t[sl][..., 0]; ov[..., 2] = t[sl][..., 2]; ov[..., 1] = t[sl][..., 3]
        ov[..., 3] = 0.45 * (t[sl][..., [0, 2, 3]].max(-1) > 0.3)
        ax.imshow(np.rot90(ov))
        g = nib.load(f"{O}/gmwmi_on_ref.nii.gz").get_fdata()[sl]
        ax.contour(np.rot90(g > 0.3), levels=[0.5], colors="yellow", linewidths=0.4)
        ax.set_title(f"{name}, {'sag cor axi'.split()[k]} slice {c[k]}", fontsize=8); ax.axis("off")
fig.suptitle(f"5tt_coreg on the reference grid: red cortical GM, blue WM, green CSF; yellow = GMWMI > 0.3. WM Dice vs ref FA>0.2: {q['dice_5ttWM_vs_refFA02WM']:.3f}", fontsize=9)
fig.tight_layout(); fig.savefig(f"{O}/act_overlay.png", dpi=150)
