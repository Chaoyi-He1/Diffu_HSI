# Phase 5, a diffusion prior centred on W: Results

**Spec:** `docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md` with rulings 1-16 (the final design: ruling 12, 1c6250c, committed before the pilot).
**State:** done. The pilot is in section 1, the test cubes (five training runs per method) in sections 3-7.

**Result in short.** On flowers the diffusion prior B_W is the most accurate method: 3.0 % lower RMSE than the best regressor on the training sensor and 6.7 % lower than the best regressor averaged over 15 changed settings. On HSI-Drive it is level with the best regressor on average
(+1.0 % [-1.0, +3.1]) and worse than it at 30 and 20 dB. It beats both classical methods on both datasets. "Diffusion is the best choice for this sensor" is **not** supported; the registered second headline is. Everything is simulated.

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
(evaluation script, 64 cubes, K = 8, corrected to K = 32 by the ratio of the infinite-K estimate; `Diffu_results/logs_p5/dev/clean_eval/`). These cubes chose the design. D_WA and D_WR, the two regressors built to be harder opponents, were not trained when this was written; see section 3.

## 2. Predictions of the spec that can be graded now

1. Final monitoring loss at most 0.85 (flowers) and 0.70 (HSI-Drive): 0.775 and 0.673 for version 1, the version it was written for. **Holds.**
2. Pilot B_W / W 0.88-0.97 on flowers, 0.78-0.90 on HSI-Drive, gate open on both: 0.839 and 0.779. The gate is open; both ratios lie below the predicted range (better than predicted). **Fails as written.**
3. Within 5 % of D_W on device 1, better on device 2: 13 % and 8 % better on device 1. **Fails as written** (better than predicted); device 2 as predicted.
4. At least 25 % better than B+ on both: 44 % and 45 %. **Holds.**
5. Coverage 0.85-0.95. **Holds.**

Predictions 2-5 were written before rulings 2-12 changed the design.

## 3. The test cubes, five training runs per method

`sensor/report__p5_wiener_diffusion.json`, taken once on 2026-12-23 at 21:13 UTC (code of d5dfb10) from 1,078 records, all scored from the export of e81b33b. 76 flower classes that no earlier phase used, 100 new HSI-Drive patches ("fresh" cubes, these decide); the 50 + 50 old test cubes give the same
answer to all 12 statements. The networks were frozen (`p5_networks_{F,V}.json`) before the first test cube was read. The scoring was stopped by hand after 662 records and continued with `--missing`; the first 662 files did not change.

**Methods.** W, W_mix: classical, no network. D_W: regressor that starts from W. D_WA: the same with turned cubes and sequential readings only. D_WR: the same with random sensors in training (flowers only). "+cm": with the additions B_W has (cube-mean part, average over turns, factors). B_W: mean of 32 draws.

| RMSE, % | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| Flowers: W | 0.724 | 1.131 | 1.565 | 2.248 | 1.919 |
| Flowers: W_mix | 0.721 | 1.104 | 1.513 | 2.132 | 1.806 |
| Flowers: D_W | 0.736 | 1.093 | 1.435 | 1.964 | 1.791 |
| Flowers: D_W+cm | 0.690 | 1.021 | 1.335 | 1.838 | 1.678 |
| Flowers: D_WA | 0.728 | 1.076 | 1.390 | 1.890 | 1.797 |
| Flowers: D_WA+cm | 0.685 | 1.005 | 1.313 | 1.832 | 1.677 |
| Flowers: D_WR | 0.766 | 1.118 | 1.476 | 2.001 | 1.789 |
| Flowers: D_WR+cm | 0.698 | 1.040 | 1.357 | 1.867 | 1.610 |
| Flowers: **B_W** | 0.682 | 0.971 | 1.261 | 1.755 | 1.456 |
| HSI-Drive: W | 0.703 | 1.145 | 1.478 | 1.990 | 1.579 |
| HSI-Drive: W_mix | 0.632 | 1.014 | 1.313 | 1.784 | 1.400 |
| HSI-Drive: D_W | 0.628 | 0.912 | 1.128 | 1.425 | 1.250 |
| HSI-Drive: D_W+cm | 0.587 | 0.865 | 1.074 | 1.407 | 1.194 |
| HSI-Drive: D_WA | 0.588 | 0.852 | 1.054 | 1.405 | 1.212 |
| HSI-Drive: D_WA+cm | 0.566 | 0.823 | 1.019 | 1.391 | 1.153 |
| HSI-Drive: **B_W** | 0.550 | 0.833 | 1.056 | 1.422 | 1.118 |

RMSE ratio of B_W over the opponent, 95 % interval; device 1 is the mean of the four SNRs; bold: B_W is worse.

| B_W over | Flowers, device 1 | Flowers, 15 changed settings | HSI-Drive, device 1 | HSI-Drive, device 2 |
|---|---|---|---|---|
| W | 0.844 [0.829, 0.860] | 0.803 [0.784, 0.822] | 0.734 [0.666, 0.810] | 0.708 [0.632, 0.793] |
| W_mix | 0.869 [0.852, 0.887] | 0.837 [0.818, 0.857] | 0.822 [0.777, 0.870] | 0.799 [0.739, 0.863] |
| D_W | 0.896 [0.880, 0.913] | 0.871 [0.855, 0.887] | 0.930 [0.903, 0.957] | 0.894 [0.859, 0.931] |
| D_W+cm | 0.959 [0.948, 0.971] | 0.918 [0.907, 0.929] | 0.973 [0.954, 0.991] | 0.936 [0.902, 0.971] |
| D_WA | 0.918 [0.902, 0.934] | 0.865 [0.851, 0.880] | 0.981 [0.951, 1.013] | 0.922 [0.888, 0.958] |
| D_WA+cm | 0.970 [0.958, 0.981] | 0.920 [0.908, 0.931] | 1.010 [0.990, 1.031] | 0.969 [0.934, 1.006] |
| D_WR | 0.872 [0.853, 0.891] | 0.863 [0.846, 0.880] | - | - |
| D_WR+cm | 0.944 [0.934, 0.955] | 0.933 [0.923, 0.944] | - | - |

| Statement | Holds |
|---|---|
| M1, M2: B_W beats W and W_mix on device 1 (flowers, HSI-Drive) | yes, yes |
| M3a: beats W and W_mix on the changed settings, flowers | yes |
| M3b: beats every regressor on the changed settings, flowers, D_WR included | yes; 13 of 15 settings singly, 2 undecided (5 states at 40 and 20 dB, against D_WR+cm), 0 lost |
| M4: at most 5 % less accurate than every regressor on device 1, mean of four SNRs | yes on both; flowers 3.0 % better than the best one, HSI-Drive undecided |
| M5a: the draws describe the error better than a Gaussian field around the same estimate (CRPS) | yes on both, but small: 0.8 % and 3.3 % |
| M5b: lower CRPS than every regressor with a Gaussian error field | yes on both; marginal on HSI-Drive (0.977 [0.957, 0.998]) |
| M6: the same for 8 x 8 and 16 x 16 block means, both datasets | not established (HSI-Drive) |
| M7: 5 states, 40 and 20 dB, against every opponent | not established (level with D_WR+cm) |
| "fixed": more accurate than every regressor on device 1, both datasets | no, so the first headline may not be used |

Pixel patterns and snapshot (flowers): B_W beats W at all ten settings, by 4 to 23 %. W is the only opponent there. A regressor trained for the pattern (Phase 3c) was level with or better than B_W on the old cubes, and says nothing about regressors that start from W.

## 4. Where B_W does not win

| B_W over, HSI-Drive | 60 dB | 40 dB | 30 dB | 20 dB |
|---|---|---|---|---|
| D_W+cm | 0.937 [0.911, 0.963] | 0.962 [0.941, 0.984] | 0.983 [0.959, 1.007] | 1.011 [0.991, 1.031] |
| D_WA | 0.935 [0.905, 0.966] | 0.977 [0.946, 1.010] | 1.002 [0.962, 1.043] | 1.012 [0.972, 1.053] |
| D_WA+cm | 0.972 [0.947, 0.997] | 1.012 [0.989, 1.036] | **1.035 [1.008, 1.064]** | **1.022 [1.001, 1.044]** |

- **HSI-Drive, 30 and 20 dB:** the best regressor is more accurate, by 3.5 % and 2.2 % (at 20 dB undecided with the dataset's own seed variance). At 30 dB alone the 5 % margin of M4 is not kept either (upper bound 1.064). The report's text gives only the mean of the four SNRs; these losses stand in its field `wins_and_losses`.
- **HSI-Drive, block means:** the RMSE of B_W is 10 % [5, 15] higher (8 x 8) and 12 % [6, 18] higher (16 x 16) than that of D_WA+cm, 6 % and 9 % higher than that of D_W+cm. The report prints these ratios without intervals and does not say "worse".
- **Why (post hoc):** the mean spectrum of the cube. Its squared error is 23 to 40 % higher for B_W than for D_WA+cm on device 1, and it holds 26 to 45 % of B_W's squared error there. Without that one coefficient per band B_W would lead by 3 % (0.968 [0.956, 0.981]). On device 2 the regressor's advantage in the mean is gone.
  B_W has a cube-mean part that knows no sensor; the regressor's was trained for device 1. A better one needs new cubes to be claimed.
- **HSI-Drive, device 2,** the only changed sensor scored there: undecided against D_WA+cm (0.969 [0.934, 1.006]), better than the others. The report's reading "every changed sensor exists for flowers only" is wrong for device 2.
- **5 states:** level with D_WR+cm.
- **Cost:** 1,568 network calls and 2.2 s per cube, against 1 to 8 calls and 0.005 to 0.04 s. One draw instead of 32 is 12 % (flowers) and 32 % (HSI-Drive) worse and loses to every regressor with the additions (development cubes).

## 5. Four independent checks, and what they correct

Each ran on its own code after the report was committed; scripts and output in `Diffu_results/logs_p5/section4/checks/` (disk only).

- **Statistics:** 32,670 numbers of the report recomputed from the records without the repository's code: no wrong number, flag or verdict (largest relative gap 1.2e-12).
- **Scores:** 890 per-cube RMSEs recomputed on a GPU, with readings, metric, W and W_mix programmed anew: the largest gap is 3e-4 percentage points. The estimate of B_W does not use the true cube; all methods get the same reading. The sampler itself was run, not reprogrammed; CRPS was not recomputed.
- **Other statistics** (ratio of means, pooled RMSE, medians, two-way bootstrap, leaving out runs, sensors or cubes): M1, M2, M3a, M3b and M4 on flowers hold in all of them, apart from one median on the old cubes. **M4 on HSI-Drive is the fragile one.** The worst run of B_W still beats the best run of every regressor on flowers.
- **A critical reading** found points that the headline does not tell:

1. **The lead over D_WR is not an effect of the changed sensor.** B_W / D_WR+cm is 0.933 on the 15 changed settings and 0.932 on the unchanged device 1 at the same SNRs. D_WR carries over to a new sensor as well as B_W does; B_W is about 7 % better than it everywhere on flowers. Against the regressors trained for one sensor the lead does grow
   with the change: from 0.948 to 0.918 (D_W+cm) and from 0.961 to 0.920 (D_WA+cm).
2. "15 changed sensors" are 15 settings with 12 different response matrices (three are scored at two SNRs). With equal weight per matrix the ratio against D_WR+cm is 0.928. Only device 2 is another measured device; the others are computed from device 1 (three of them blends with device 2).
3. Device 2 was one of the five settings on which B_W's design was chosen (ruling 1). Its training never saw it, its design did.
4. D_WR is a modest many-sensor regressor: a quarter of its training readings come from a changed sensor, and it does not get the response matrix.
5. **Unequal design work.** B_W went through three versions and many trials, the regressors through few; version 3 over version 1 was worth 4.3 % (flowers) and 2.2 % (HSI-Drive) to B_W, about its lead. On development cubes, averaging five regressor runs gains about 2 %, and refitting their factors for the known changed sensor about 2 % more.
   An estimate, not a test: the leads on flowers would shrink from 3 % to about 1 % and from 7 % to 3-5 %, and on HSI-Drive the regressor would be about 3 % ahead.
6. **The RMSE is taken on the 64-band grid** to which the loader interpolates the 31 bands (the convention since Phase 0; W and all networks alike). On the 31 bands themselves the errors are about 18 % larger in the record checked, and B_W / D_WA+cm rises by about 1 % (one run each): flowers 0.967 to 0.974, HSI-Drive 1.008 to 1.019.
   So on HSI-Drive "undecided" is close to "the regressor is better".
7. The calibration factors were measured again in every scoring process and differ in the last digits (GPU rounding, 1e-15), so their hashes differ between the records of one run. No effect on the scores.

**The sentence I would write in a paper:** with simulated readings, a known response and white noise of known level, one diffusion prior, averaged over 32 draws, had 7 % lower RMSE than the best of our regressors on average over 15 settings with changed sensors, on flowers; it led the many-sensor regressor by the same margin on the
unchanged sensor. On the training sensor it was 3 % more accurate than the best regressor on flowers and level with it on HSI-Drive, where it was worse at 30 dB and for block means. It needs 2.2 s per cube instead of 0.04 s.

## 6. Predictions

| Prediction | Outcome | |
|---|---|---|
| Spec 5, 3: within 5 % of D_W on device 1, better on device 2 | 0.896 and 0.930 against bare D_W; device 2 0.813 and 0.894 | first part fails (better than predicted), second holds |
| Spec 5, 5: coverage 0.85-0.95 | 0.873-0.905 by setting | holds (single cubes 0.42-1.00) |
| Ruling 8: W_mix beats W on HSI-Drive, not on flowers | 0.893; 0.971 [0.951, 0.993] | second part fails |
| Ruling 15: M3b and M4 hold, "best for this sensor" fails on HSI-Drive as undecided | so it came | holds |
| Ruling 16: HSI-Drive, device 1, B_W / D_WA between 0.99 and 1.02, no win | 1.010 | holds |
| Ruling 16: ruling 15's development numbers are too kind to B_W | HSI-Drive, device 1: yes; flowers and device 2: no | partly |

## 7. Limits

- Simulated readings only; the response and the noise level are known exactly; white Gaussian noise. Nothing was tested with an error in them.
- Changed sensors: flowers only, apart from device 2. One cube per class. HSI-Drive: 12 recording runs, whose numbers follow directly on those of training runs with other scene codes.
- One network size and training recipe per method, all of this project; no published reconstruction network was compared.
- **One model per dataset.** Nothing here says how one model does on several datasets (measured in Phase 6: `2026-12-26-one-model-three-datasets-RESULTS.md`).
- The seeds were trained from different commits with equivalent code (B_W flowers: b3798ec, 0fc18e9, 5136d42 x 3; HSI-Drive: 0d08fa7, 0fc18e9, 5136d42 x 3; D_W: 2f359de x 2, 8407ae3, 5136d42 x 2; D_WA: 5136d42, 9784742 x 4; D_WR: 0fc18e9 x 3, 5136d42 x 2; checked before the freeze). The epoch files of D_W's seeds 42-44
  hold only the number of cubes; an auditor recomputed them with the same result.
- Between the runs B_W varies by 0.15 to 0.2 %, the regressors with the additions by 0.3 to 0.7 %.
