# Phase 5, a diffusion prior centred on W: Results

**Spec:** `docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md` with rulings 1-12 (the final design: ruling 12, 1c6250c, committed before the pilot).
**State:** the pilot is done. Section 4 (the test cubes) has not started; it needs the user's go-ahead and the number of runs per method.

## 1. The pilot (calibration cubes, one run, no test cube)

`sensor/diag__p5_pilot.json`, written once at 18:07 UTC on 2026-12-22 from the export of f1e5119: 68 cubes per dataset, K = 32, 50 steps. **The gate is open on both datasets.**

| RMSE, % | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| Flowers: W | 0.650 | 1.032 | 1.460 | 2.090 | 1.738 |
| Flowers: W_mix | 0.661 | 1.060 | 1.486 | 2.040 | 1.722 |
| Flowers: D_W (3 runs, bare) | 0.691 | 1.030 | 1.337 | 1.834 | 1.660 |
| Flowers: **B_W** (1 run) | **0.618** | **0.895** | **1.157** | **1.587** | **1.351** |
| HSI-Drive: W | 0.657 | 1.047 | 1.347 | 1.801 | 1.454 |
| HSI-Drive: W_mix | 0.596 | 0.948 | 1.234 | 1.680 | 1.330 |
| HSI-Drive: D_W (3 runs, bare) | 0.615 | 0.892 | 1.108 | 1.421 | 1.233 |
| HSI-Drive: **B_W** (1 run) | **0.534** | **0.811** | **1.030** | **1.382** | **1.116** |

| Mean of the four device-1 SNRs | Flowers | HSI-Drive |
|---|---|---|
| B_W / W | **0.839** [0.823, 0.856], 67/68 cubes | **0.779** [0.742, 0.818], 68/68 |
| B_W / W_mix | **0.832** [0.815, 0.849], 68/68 | **0.851** [0.839, 0.864], 68/68 |
| B_W / D_W, bare (no verdict, ruling 7) | 0.873 [0.848, 0.899] | 0.919 [0.887, 0.953] |

- B_W beats W and W_mix at every one of the ten settings. Leaving out any one source image or recording run moves B_W / W to 0.837-0.843 and 0.766-0.786.
- 90 % coverage of the draws 0.91-0.92 at all ten settings; CRPS 0.75-0.95 of W's.
- The intervals hold the scatter of the cubes only: B_W has one run.
- I recomputed the ratios and intervals from the per-cube values with separate code; they agree to three digits. W is clamped to the range here and was not in the earlier pilot (up to 6 % on a single cube at 20 dB).

**What the pilot does not show.** D_W is the weaker version of the regressor. With everything B_W has (ruling 10) and on the development cubes, the lead shrinks to about 3 % on flowers and 3.5 % on HSI-Drive on the training sensor and to about 6 % on the mean of the 15 changed sensors
(evaluation script, 64 cubes, K = 8, corrected to K = 32 by the ratio of the infinite-K estimate; `Diffu_results/logs_p5/dev/clean_eval/`). These cubes chose the design. D_WA and D_WR, the two regressors built to be harder opponents, are not trained yet.

## 2. Predictions of the spec that can be graded now

1. Final monitoring loss at most 0.85 (flowers) and 0.70 (HSI-Drive): 0.775 and 0.673 for version 1, the version it was written for. **Holds.**
2. Pilot B_W / W 0.88-0.97 on flowers, 0.78-0.90 on HSI-Drive, gate open on both: 0.839 and 0.779. The gate is open; both ratios lie below the predicted range (better than predicted). **Fails as written.**
3. Within 5 % of D_W on device 1, better on device 2: 13 % and 8 % better on device 1. **Fails as written** (better than predicted); device 2 as predicted.
4. At least 25 % better than B+ on both: 44 % and 45 %. **Holds.**
5. Coverage 0.85-0.95. **Holds.**

Predictions 2-5 were written before rulings 2-12 changed the design.
