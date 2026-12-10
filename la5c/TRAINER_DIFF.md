# LA5c trainer vs HCP trainer (LobeINR, fixed weighting)

The LA5c runs record `train_tf_md5 = 120ecd67ced95967e2c7d920a840707f` (`la5c/code_steps/r2b/train_tf.py`).
The HCP runs of `r2b`, `tw40`, `r2b_ss` and `tw40_ss` record `d7d894c318863f9bcf10030782a7a553`
(`methods/lobeinr_fixed/train_tf.py`).

The two files as run differ in two lines only, the `sys.path` entries that point at the helper modules
(lines 55-56). Each pointed at the copy of `needlet_v14` on the server that ran it. Everything else
is byte-identical: the model, losses, lobe layer, optimizer, schedule and defaults.

The helper modules are also identical apart from the MRtrix3 path:
- `la5c/code_steps/r2b/decomp.py` and `methods/lobeinr_fixed/decomp.py` share md5 `9bcd02fc8385d34ffbc49099314df354`.
- `la5c/code_steps/v14/*` matches `shared/needlet_v14/*` (`data_v11.py`, `lobes_v14.py`, `model_v11.py`, and
  `bridge/{data_v11,model_v11,predict_bridge}.py`, `bridge/eval/common.py`).

What does differ between the LA5c and HCP runs is the run configuration, not the code:
- The LA5c run script (`la5c/scripts/ext/run_lobeinr_t.sh`) passes the environment inline, with the
  single-shell lobe weights `LAMBDA_DARD=6.716e-05`, `LAMBDA_DSEP=0.006716`.
- It sets `EPOCHS = MIN_EPOCHS = 40 x 901679 / n_voxels(mask_full)`. This matches the number of optimizer steps
  of the 40-epoch HCP runs.
