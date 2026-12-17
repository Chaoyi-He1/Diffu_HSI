# Phase 3c — regressors trained for the noisy spatial down-sampling settings: design and pre-registration

Date: 2026-12-17. Written and committed before any record of the new method exists on a gate or test cube.

## 1. Why

Phase 3b (`2026-11-16-b-plus-and-zero-shot-generality-design.md`, part B.3) scored the guided diffusion prior B⁺ on
spatial down-sampling against a regressor that had never seen a missing pixel (D, 19–24 % RMSE) and against classical
interpolation. Neither answers "is diffusion better than regression here?": the zero-shot D is broken by construction.
Phase 1 did train regressors for down-sampling, but noise-free. On B⁺'s own 50 cubes they reach 2.036 % (×4) and 4.303 %
(×8) against B⁺'s 3.651 % and 5.810 % at 60 dB, so the one down-sampling setting where B⁺ beat the interpolation (×4 at
30 dB, 3.993 against 4.380 %) has no trained-regressor reference. The user asked (2026-12-17) for the noisy down-sampling
regressors in every down-sampling setting the diffusion was evaluated in.

## 2. Settings and methods

The three `stride` settings of `scripts/sensor/scenarios_3b.py`, unchanged: `stride_4_60`, `stride_8_60`, `stride_4_30`
(Device 1, sequential, white Gaussian noise, the same per-file noise as the existing records).

**DT**, one regressor per setting, trained on that setting only:

- Centre: `L_interp_plain`, the stronger of the two classical interpolations at all three settings (the interpolated
  readings through the sequential MMSE at σ²).
- Scale map `s`: the RMS of `x − centre` per band, separately for measured and unmeasured pixels, over 500 evenly spaced
  training files at epoch 0 (`scripts/sensor/make_pixel_s_table.py`), floored like D's. It also tells the network which
  pixels were measured.
- Network, loss and optimiser: D's (`regress_fam`, input `[0, centre, s]`, target `(x − centre) / s`, L1, base 64,
  batch 8, 100 epochs, lr 1e-4 cosine, seed 42). New measurement noise every epoch.
- Checkpoint: the epoch with the lowest monitoring loss on the 800 non-gate validation files, every epoch monitored,
  ties to the earlier epoch (the B-track rule). Epoch 100 is reported as a control.

Compared with the existing records, none of which is re-run: B⁺ (and B), `L_interp_plain`, the zero-shot D.

**The comparison is deliberately asymmetric.** DT knows the stride and the noise level at training time; B⁺ is the same
prior and kernel as everywhere else. The result measures what "no retraining" costs in accuracy. It is not a comparison
of two zero-shot methods.

## 3. Metric and decision rule (per setting)

Per-cube RMSE in % of the [0, 1] range on B's 50 test cubes (`ddpm1000_subset`); paired difference DT − B⁺ with the
source-image-clustered SE (`scripts/paired_stats.py`).

- **Regression better:** mean difference + 2 SE < 0.
- **Diffusion better:** mean difference − 2 SE > 0.
- **Tie:** otherwise.

The 200 gate cubes are scored too (DT and `L_interp_plain`) and reported. The report is written once
(`scripts/sensor/compare_trained_regressor.py` refuses an existing file).

## 4. Predictions

| | setting | DT, 50 cubes | against B⁺ | against `L_interp_plain` |
|---|---|---|---|---|
| P1 | `stride_4_60` | 2.0–2.4 % | regression better (B⁺ 3.651) | better (2.577) |
| P2 | `stride_8_60` | 4.2–4.6 % | regression better (B⁺ 5.810) | better (4.770) |
| P3 | `stride_4_30` | 2.9–3.7 % | regression better (B⁺ 3.993) | better (4.380) |

P3 is the open one: D's full-resolution error at 30 dB is already 2.435 %, and only 1 / 16 of the readings are left to
average the noise over.

What would count against "a regressor trained for the setting beats the guided prior on down-sampling": a tie or
"diffusion better" at any setting.

## 5. Limits

One seed per network. The monitoring files share source images with the gate cubes (the B-track's caveat). Simulated
measurements only. DT gives no uncertainty, so nothing is claimed about CRPS or coverage. Random missing pixels
(`dead_50`, `dead_90`) have the same gap and are not part of this note.
