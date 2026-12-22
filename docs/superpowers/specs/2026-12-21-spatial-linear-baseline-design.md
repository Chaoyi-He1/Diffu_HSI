# The missing baseline: a spatial-spectral linear estimate (W), and a repair of both networks

Written and committed before W was scored on any test cube and before any network of part B was trained. The user decided on 2026-12-21:
"先补基线再修网络" (add the baseline, then repair the networks); the oral trainings of Phase 4 stay paused.

## 1. Why

Every phase compared the regressor D and the guided prior B+ with each other and with L, the linear MMSE estimate that treats the **pixels as
independent**. Both networks see the whole 64 x 64 patch and can average noise over neighbouring pixels; L cannot. The classical method that can is
the same linear MMSE with a spatial covariance (a Wiener filter). A design review of Phase 4 (2026-12-21) pointed out that it was never tried, and found on
calibration cubes that it beats both networks. I repeated the comparison with an independent implementation before writing this.

**What is already known, all on the 68 calibration cubes per dataset** (no test cube): W's mean RMSE against the best single D seed, in % of the range.

| | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| Flowers, D / W | 1.03 / 0.66 | 1.71 / 1.05 | 2.43 / 1.49 | 3.60 / 2.16 | 4.41 / 1.79 |
| HSI-Drive, D / W | 0.87 / 0.68 | 1.44 / 1.08 | 1.68 / 1.39 | 1.97 / 1.84 | 1.96 / 1.50 |

On 12 of them B+ (4 draws) lost to W on every cube at 30 and 20 dB, on both datasets. W's 90 % intervals covered 91 % on flowers. So part A is a confirmation
on the test cubes, not a blind test.

## 2. The estimate W

A cube is one stationary Gaussian field: a mean spectrum plus DCT coefficients c_k ~ N(0, C_b(k)), independent over the frequencies k, with one 31 x 31
covariance per radial bin b = round(|k|) (90 bins). The mean and the covariances are measured on 3,000 training patches of the dataset, the same draw the
dataset's per-pixel prior was fitted on. **No parameter is tuned.** Given white noise of known variance the posterior is exact:

- sequential: one gain per bin; snapshot: the mosaic's 4096 x 4096 covariance is decomposed once; fully measured subsets of pixels: a direct or
  conjugate-gradient solve (mean only).
- A changed sensor enters through its known response matrix, as in B+. Nothing is refitted.

Code: `data_loader/spatial_mmse.py` (tested against the dense posterior), `scripts/sensor/make_spatial_prior.py`. The prior file is read wherever a
linear prior is, so in a record made with it the method `L` is W.

W does not cover the five non-Gaussian-noise settings of Phase 3b (Poisson, saturation, quantisation). They need a per-element noise variance, which couples
the frequencies. No claim is made about them.

## 3. Part A: W on the test cubes

Cubes: the 50 flower and 50 HSI-Drive test cubes of Phase 3d. Every existing record is used as it is; only W's records are new, each scored once.

| Group | Settings | W is compared with |
|---|---|---|
| specialists | device 1 sequential at 60, 40, 30, 20 dB; device 2 at 30 dB; both datasets | D (flowers: 6 seeds; HSI-Drive: 2), B+ |
| one model for both datasets | the same | D_M, D_X (6 seeds each), B+_M. W takes, per cube, the prior of the dataset favoured by Phase 3e's stored cube weights |
| snapshot | device 1 at 60, 40, 30, 20 dB, device 2 at 30 dB; flowers | D, B+ (one run each) |
| changed sensor | the 14 fully measured Phase 3b settings (blend, shift, gain, fewer states); flowers | D, B+ (one run each) |
| pixel patterns | dead_50, dead_90, stride_4_60, stride_8_60, stride_4_30; flowers | B+, interpolation, DT (trained per stride setting) |

Per contrast: r = log(RMSE of the other / RMSE of W), paired per cube, clustered SE (flowers: source image, HSI-Drive: recording run) plus the variation between seeds
where there are several, Welch-Satterthwaite df, 95 % t interval. **Verdict:** "W" if the interval is above 0, the other method if below, otherwise "undecided".

**Main statements (4):** D and B+ against W on each dataset, averaged over the four device-1 SNRs. Everything else is judged per setting by the same rule, without a
correction for the number of settings. Reported only: CRPS (B+ / W) and 90 % coverage, W with the other dataset's prior, geometric means.

Report, written once: `sensor/report__w0_spatial_baseline.json` (`scripts/sensor/compare_spatial_baseline.py --part a`).

**Consequence.** If W wins a main statement, no text of this project may recommend that network over "a linear method" for that dataset without naming W. The public
conclusion page and HANDOFF are corrected as soon as the report exists, whatever it says.

## 4. Part B: repair both networks, pilot first

- **D_W.** The regressor of Phases 3 / 3d with one change: its centre and scale map are W's posterior mean and SD instead of L's. Network, loss, optimiser, family of
  settings (sequential and snapshot, 20-60 dB), 100 epochs and checkpoint rule are unchanged (`check_run_args.py`). Two datasets x seeds 42, 43 = 4 trainings.
  An untrained network of this kind returns W itself, so it can only lose to W by over-fitting or by the L1 loss.
- **B+f.** The diffusion prior is not retrained. B+'s last step models the error of the guided draws as independent between pixels. B+f gives that error one 64 x 64 covariance per
  spatial-frequency bin, so the step can average noise over neighbours. The kernel is measured on the 68 calibration cubes at the setting it is used at (K = 8 guided draws).
  Bins with too few coefficients share one spectral shape. Sequential settings only.

**Pilot, on the calibration cubes** (`scripts/sensor/pilot_spatial_repair.py`, `sensor/diag__w1_pilot.json`, written once): L, W, D, D_W, B+, B+f at the five settings. B+f is cross-fitted
(the cubes are halved by source image / run; each half uses the other half's kernel). Also reported: B+f with the 20 dB device-1 kernel at every setting.

**Gate for the oral trainings:** open if, on at least one dataset, D_W or B+f is more accurate than W over the four device-1 SNRs (interval below 1). If it stays shut, no oral network is
trained before the user has decided on another direction. If it opens, the Phase 4 spec is revised first.

**Test cubes, once, after the pilot is written and whatever it shows:** D_W (both seeds) and B+f (kernel from all 68 calibration cubes, K = 32) at the five settings. The same
rules as in part A: each against W (main: the mean over the four SNRs), against its original, and B+f against D_W.
Report: `sensor/report__w1_repaired_networks.json`.

## 5. Predictions

1. All four main statements of part A say "W", and D / W is at least 1.4 on flowers at every setting.
2. HSI-Drive: D / W is 1.00-1.25 at 20 dB and at least 1.15 at 60 dB.
3. Snapshot, device 1: W beats D at 60 dB, is undecided at 30 dB, and beats B+ at all four SNRs.
4. Changed sensor: W beats B+ in at least 12 of the 14 settings.
5. Pixel patterns: W beats B+ in all five.
6. One model for both: W with the picked prior beats D_M, D_X and B+_M on both datasets (mean over the SNRs).
7. W's 90 % coverage lies between 0.86 and 0.95 at all ten settings.
8. D_W beats W on both datasets over the four SNRs, by 2-15 %.
9. B+f is at least 15 % better than B+ on both datasets and does not beat W on either.

1-7 are graded in the first report, 8 and 9 by hand in the results note.

## 6. Limits

- One Gaussian field per dataset, fitted to 64 x 64 patches of these datasets and to simulated white noise. W's advantage may shrink on data with sharper
  structure or on a real sensor whose noise is not white. The simulation favours any method that knows the noise model, and all of them do.
- D_F's and B+'s snapshot and Phase 3b records are single runs; so are B_F and B_V.
- D_W has two seeds.
- The calibration cubes of HSI-Drive come from the monitoring runs that also choose D_W's epoch, so the pilot slightly favours D and D_W there. The test cubes do not have this problem.

## 7. Cost

Part A: a few GPU minutes per record at most (no network). Part B: 4 trainings of about 6 h, about 3 GPU h for the kernels, about 6 GPU h for the records.

## 8. Rulings

All five were made on 2026-12-21 after an independent review of the code and before any W record on a test cube or any of ruling 2's snapshot records
existed. D_W was training; its monitoring losses were in the log and had not been looked at. (Corrected on 2026-12-22: 8407ae3 said here that no validation of D_W existed. The rulings are unchanged.) The review found no error in the code and no unfair advantage of W.

1. **Networks with few seeds.** D_V has two seeds, so its seed part would have 1 df. On the calibration cubes W beats both seeds by 20-29 % and the rule of section 3 still says
   "undecided". Where D_V is compared with W, its between-seed variance is therefore pooled, per setting, with that of the two regressors with six seeds on the
   same HSI-Drive cubes (D_M, D_X): 11 df. D_W gets a **third seed (44)** on both datasets, and its variance is pooled over the two datasets: 4 df, in the pilot, the gate and part B.
   Reported next to it: the interval with D_V's own variance, and every seed alone against W.
2. **Single runs of D.** D_F's seed SD is 0.02 at 60 dB, 0.12 at 40 and 30 dB and 0.17 at 20 dB, so one run says little. Snapshot mode is scored with D_F's six seeds (30 new records, no
   training). The changed-sensor records stay as they are. Their single D run gets D_F's between-seed variance at the same SNR on the unchanged sensor (5 df). B+ has one run
   everywhere; its verdicts are for that run.
3. **Correction of section 2.** For flowers the 3,000 files are not the draw of `linear_prior_R1.npz` (that fit had set 300 files aside); 979 files are shared. Refitting on the
   other draw changes W's calibration error by at most 0.4 %. The prior is not rebuilt.
4. **Pinned priors.** sha256 of the scored priors: flower `49da13938a29...`, drive `8d59fd5fdaed...`; their configs are committed with this ruling.
5. **Reported in addition:** flowers split into P022, the only test folder that also holds training patches (6 of 50 test cubes), and the rest. B+ is a mean of 32 draws (20 in
   the changed-sensor and pixel records), which raises its RMSE by an estimated 1-3 % over an exact mean.
