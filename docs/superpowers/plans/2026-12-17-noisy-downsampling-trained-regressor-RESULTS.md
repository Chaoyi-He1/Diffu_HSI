# Phase 3c — regressors trained for the noisy spatial down-sampling settings: Results

Spec and pre-registration: `docs/superpowers/specs/2026-12-17-noisy-downsampling-trained-regressor-design.md`
(committed as 8dd5932 before any record existed). Results of 2026-12-18. Conventions as in the Phase 3b results note:
RMSE in % of the [0, 1] range, B's 50 test cubes (`ddpm1000_subset`, 45 source images), "± SE" the
source-image-clustered SE of a paired difference.

**DT** is a regressor trained for one setting (stride and noise level known at training time, about 5.7 GPU-hours each).
**B⁺** is the guided diffusion prior of Phase 3b, the same network and kernel in every setting, never trained on a
missing pixel. `L_interp_plain` is interpolation of the readings followed by the linear MMSE. The zero-shot D is the
Phase 3 regressor, which has never seen a missing pixel.

## 1. Result: regression is better in all three settings

Reports `sensor/report__p3c_downsample_DT.json` (the pre-registered checkpoint) and
`sensor/report__p3c_downsample_DT_ep100.json` (the control).

| setting | DT (epoch) | B⁺ | B | `L_interp_plain` | zero-shot D | DT − B⁺ ± SE (ratio; cubes DT wins) | DT − interp ± SE | rule (§3) |
|---|---|---|---|---|---|---|---|---|
| `stride_4_60` (×4, 60 dB) | **2.252** (52) | 3.651 | 3.664 | 2.577 | 20.243 | −1.399 ± 0.067 (0.617; 50 / 50) | −0.325 ± 0.043 | regression |
| `stride_8_60` (×8, 60 dB) | **4.405** (13) | 5.810 | 5.789 | 4.770 | 23.561 | −1.405 ± 0.088 (0.758; 49 / 50) | −0.365 ± 0.066 | regression |
| `stride_4_30` (×4, 30 dB) | **2.791** (41) | 3.993 | 3.978 | 4.380 | 19.499 | −1.202 ± 0.060 (0.699; 50 / 50) | −1.589 ± 0.191 | regression |

The differences are 16 to 21 clustered SE from zero. Against the original B they are −1.412 ± 0.071, −1.384 ± 0.090 and
−1.188 ± 0.062.

On all 200 gate cubes DT scores 2.179 / 4.341 / 2.788 and `L_interp_plain` 2.526 / 4.672 / 4.402; on the 150 gate
cubes outside the test subset DT scores 2.155 / 4.319 / 2.787. The 50 test cubes are not an easy subset for DT.

### Control: the last epoch instead of the selected one

| setting | DT, epoch 100 | DT − B⁺ ± SE (ratio; cubes DT wins) | DT − interp ± SE | rule |
|---|---|---|---|---|
| `stride_4_60` | 2.342 | −1.309 ± 0.070 (0.641; 50 / 50) | −0.235 ± 0.048 | regression |
| `stride_8_60` | 4.841 | −0.970 ± 0.095 (0.833; 45 / 50) | +0.071 ± 0.103 | regression |
| `stride_4_30` | 2.905 | −1.088 ± 0.066 (0.728; 50 / 50) | −1.475 ± 0.199 | regression |

The decision against B⁺ does not depend on the checkpoint choice. The gain over interpolation at ×8 does: at epoch 100
the ×8 regressor is no better than `L_interp_plain`.

## 2. The predictions

| | setting | predicted DT | measured | against B⁺ | against `L_interp_plain` |
|---|---|---|---|---|---|
| P1 | `stride_4_60` | 2.0–2.4 | 2.252, in range | regression better, as predicted | better, as predicted |
| P2 | `stride_8_60` | 4.2–4.6 | 4.405, in range | regression better, as predicted | better, as predicted |
| P3 | `stride_4_30` | 2.9–3.7 | **2.791, out of range** (lower) | regression better, as predicted | better, as predicted |

P3's range was wrong: the regressor is better at 30 dB than predicted. The argument behind the range ("only 1 / 16 of
the readings are left to average the noise over") overstated the cost: DT at ×4 and 30 dB (2.791) is 0.36 points
above the full-resolution D at 30 dB (2.435).

Nothing counted against "a regressor trained for the setting beats the guided prior on down-sampling" (§4 of the
spec: a tie or "diffusion better" at any setting).

## 3. Training

| run | selected epoch | monitoring loss: epoch 1 / selected / 100 | training loss: epoch 1 / selected / 100 |
|---|---|---|---|
| `regress_fam_l1_stride_4_60_b64` | 52 | 0.562 / 0.518 / 0.534 | 0.606 / 0.407 / 0.379 |
| `regress_fam_l1_stride_8_60_b64` | 13 | 0.539 / 0.521 / 0.580 | 0.571 / 0.492 / 0.350 |
| `regress_fam_l1_stride_4_30_b64` | 41 | 0.609 / 0.422 / 0.440 | 0.671 / 0.325 / 0.275 |

(Losses are in units of each run's own scale map and are not comparable between runs.) All three runs over-fit: the
training loss falls to the end while the monitoring loss turns up. The ×8 run turns at epoch 13 and ends above its
first epoch. No step was skipped for a non-finite loss or gradient.

## 4. Reading

1. **On spatial down-sampling the guided prior is not the more accurate method, with or without noise.** Phase 3b's
   one favourable down-sampling result, B⁺ ahead of interpolation at ×4 and 30 dB (3.993 against 4.380), was a
   comparison with a weak reference: a regressor trained for that setting reaches 2.791.
2. **The comparison is asymmetric, as pre-registered (spec §2).** Each DT is a separate training for one stride and one
   noise level. B⁺ needs no retraining and gives calibrated uncertainty (coverage 0.92 at 90 % in these three settings,
   Phase 3b); the price on down-sampling is 1.2–1.4 points of RMSE, i.e. 32–62 % more error than DT.
3. **The regressor adds little to interpolation at 60 dB and much at 30 dB** (−0.33, −0.36 against −1.59 points).
   This is consistent with the 60 dB error being mostly the unmeasured pixels and the 30 dB gain being denoising. That
   split was not measured here.
4. The noise-free Phase 1 regressors (`--mode regress`) score 2.036 (×4) and 4.303 (×8) on the same cubes, a little
   below DT at 60 dB (2.252, 4.405). The two differ in training mode as well as in noise; the cause was not separated.
   Those runs over-fitted early too (checkpoint of epoch 17).

## 5. Checks

- The report's means, differences, SEs and decisions were recomputed from the six records with separate code: equal.
- `L_interp_plain` inside the new records equals the Phase 3b `g_stride_*_interp.json` records on all 200 cubes (largest
  per-cube difference 1e-6): same cubes, same noise draws, same centre.
- The new records carry the same `scenario_sha`, `sigma`, `seed_scheme` and `R_sha256` as the B records they are paired
  with.
- The selected epochs (52, 13, 41) are the lowest-monitoring-loss epochs in each run's `train_log.jsonl`.

## 6. Limits

One seed per network. The 800 monitoring files share source images with the gate cubes, so the epoch choice is not
independent of the test cubes; the epoch-100 control gives the same decision. Simulated measurements only. DT gives no
uncertainty, so B⁺'s CRPS and coverage are not challenged. Random missing pixels (`dead_50`, `dead_90`) have the same
"zero-shot regressor only" gap and were not run.

## 7. Provenance

Records `sensor/eval/g_stride_{4_60,8_60,4_30}_DT.json` and `…_DT_ep100.json` (200 gate cubes each), evaluated from a
frozen export of a12d116; training code 78bbefa. Checkpoints (not in git) under
`runs/regress_fam_l1_stride_*_b64/`, epoch and sha256 in the reports. B, B⁺, the interpolation and the zero-shot D are
the Phase 3b records, not re-run. Training curves: wandb project `Diffu_HSI`, runs of the same names.
