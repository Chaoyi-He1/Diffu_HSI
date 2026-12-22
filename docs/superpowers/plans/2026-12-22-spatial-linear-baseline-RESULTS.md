# The missing baseline W on the test cubes: Results of parts A and B

**Spec and pre-registration:** `docs/superpowers/specs/2026-12-21-spatial-linear-baseline-design.md` (2f359de), rulings 1-5 in 8407ae3. Both were committed
before W was scored on any test cube.

**Report:** `sensor/report__w0_spatial_baseline.json`, written once by the queue at 00:23 UTC on 2026-12-22 from the export of 8407ae3. 74 new records, no failed job.
Part B (the repaired networks, section 11): `sensor/report__w1_repaired_networks.json`, written once at 13:48 UTC on 2026-12-22 from the same export, 40 records, no failed job.
**Sections 1-10 were written before part B. Where they say that W beats both networks, they mean the original networks.**

**W** is the linear MMSE estimate with a spatial covariance (a Wiener filter): one mean spectrum and one 31 x 31 covariance per radial spatial-frequency bin,
measured on 3,000 training patches. No network, no tuning. Like D's input and B+, it is given the sensor's response matrix and the noise level.

**Conventions.** RMSE in % of the [0, 1] range, geometric mean over cubes (and D's seeds). A ratio is exp(mean log ratio) of "other / W": above 1 means W is more accurate. Brackets: 95 % t interval,
clustered by source image (45, flowers = F) or recording run (12, HSI-Drive = V), with D's seed variance. x/50 is the number of cubes on which W is better.

## 1. Result

**W beats both networks on both datasets. All four main statements say "W".** Averaged over 60, 40, 30 and 20 dB:

| | D / W | B+ / W |
|---|---|---|
| Flowers | **1.83** [1.64, 2.04], 50/50 | **1.52** [1.45, 1.59], 50/50 |
| HSI-Drive | **1.24** [1.11, 1.40], 44/50 | **1.42** [1.28, 1.58], 48/50 |

So the main comparisons of this project (sequential mode, all 30 states, Phases 3-3e: "diffusion wins when ...", "regression wins when ...") compared two methods that both lose to a classical one.
The exceptions are in sections 4 and 5. W was not scored on non-Gaussian noise or on the noise-free Phases 0-2a.
The network-against-network numbers stand as measured. As a recommendation of either network they do not.

Omitting W was a design mistake of mine in every phase since Phase 3. The linear baseline, L, treats pixels as independent, while both networks see the whole patch.
Snapshot mode and the pixel patterns also had demosaicing and interpolation, which use neighbours to fill gaps but not to average noise.

## 2. The specialists

| RMSE, % | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| F: W | 0.66 | 1.05 | 1.46 | 2.12 | 1.73 |
| F: B+ | 1.03 | 1.85 | 2.18 | 2.75 | 2.49 |
| F: D (6 seeds) | 1.06 | 1.99 | 2.77 | 4.08 | 4.32 |
| V: W | 0.72 | 1.16 | 1.50 | 2.04 | 1.59 |
| V: B+ | 1.21 | 1.89 | 2.10 | 2.17 | 2.02 |
| V: D (2 seeds) | 0.96 | 1.56 | 1.82 | 2.23 | 2.20 |

| Ratio | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| F: D / W | 1.62 [1.54, 1.70] | 1.89 [1.66, 2.14] | 1.90 [1.68, 2.15] | 1.93 [1.61, 2.30] | 2.49 [2.34, 2.65] |
| F: B+ / W | 1.56 [1.48, 1.65] | 1.75 [1.68, 1.83] | 1.50 [1.42, 1.58] | 1.30 [1.20, 1.41] | 1.43 [1.36, 1.51] |
| V: D / W | 1.33 [1.20, 1.48] | 1.35 [1.18, 1.54] | 1.21 [1.06, 1.40] | 1.09 [0.97, 1.23] undecided | 1.38 [1.24, 1.54] |
| V: B+ / W | 1.68 [1.49, 1.90] | 1.63 [1.45, 1.84] | 1.40 [1.22, 1.61] | 1.07 [0.97, 1.18] undecided | 1.27 [1.11, 1.45] |

- Every single D_F seed loses to W at every setting (smallest SNR-averaged ratio 1.64, seed 45).
- D_V has two seeds. Each alone loses on the SNR average: 1.29 [1.16, 1.44] and 1.20 [1.08, 1.32]. With D_V's own 1-df seed variance instead of ruling 1's pooled one the interval is
  [1.06, 1.45], still "W". At 20 dB seed 43 alone is undecided (1.01 [0.92, 1.11]).
- **P022**, the one flower test folder that also holds training patches (6 cubes from 5 source images). SNR-averaged, D / W is 1.55 there and 1.87 on the other 44 cubes; B+ / W is 1.14 there and 1.58 on the others.
  At 20 dB B+ is better than W on all 6 P022 cubes (0.76) and worse on 42 of the other 44 (1.40). So on device 1 both networks do best, relative to W, where training patches come from the same folder. On device 2 B+ does too (1.13 against 1.48), but D does the opposite (3.10 against 2.42).
  Six cubes cannot show why. On the unseen folders W's lead on device 1 is larger than the average says. (The report's `by_folder` holds only D / W; the B+ values were computed afterwards from the same records.)
- **No main statement hangs on one cluster.** Leaving one out moves the four ratios to 1.82-1.84 and 1.50-1.54 (flowers) and to 1.22-1.28 and 1.40-1.47 (HSI-Drive), always "W". HSI-Drive's run S28 is the only one on which both networks beat W (0.91 and 0.95).
- **Uncertainty.** W's 90 % intervals cover 0.896-0.917 at all ten settings (B+: 0.888-0.942). W's CRPS is lower than B+'s at nine of ten settings (ratios 1.29-1.75) and undecided on V at 20 dB.
  These are means over cubes: on single cubes W's coverage runs from 0.72 to 0.98 on flowers and from 0.33 to 0.99 on HSI-Drive.
  "Usable uncertainty" is therefore no advantage of the diffusion prior over W either.

## 3. One model for both datasets

W takes, per cube, the prior of the dataset that Phase 3e's weights (computed from the measurement) favour. It gets the other dataset's prior for 3 of 500 cube-settings, all flowers at 20 dB.

| Mean of the four SNRs | D_M / W | D_X / W | B+_M / W |
|---|---|---|---|
| Flowers | 1.82 [1.72, 1.93] | 1.83 [1.76, 1.90] | 1.53 [1.45, 1.62] |
| HSI-Drive | 1.66 [1.51, 1.81] | 1.43 [1.31, 1.55] | 1.47 [1.31, 1.65] |

W wins 29 of the 30 single cells; B+_M on V at 20 dB is undecided (1.10 [0.99, 1.22]). This is not one model in the strict sense: it is two sets of statistics and a choice between them.
With the wrong dataset's prior W fails like the networks do: 3.7-6.1 times its own error on flowers, 2.9-3.9 on HSI-Drive.

## 4. Snapshot mode, flowers

| Ratio | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| D / W (6 seeds) | 1.28 [1.17, 1.41] | 1.11 [1.01, 1.21] | 0.96 [0.88, 1.05] undecided | 0.98 [0.91, 1.05] undecided | 3.68 [3.31, 4.08] |
| B+ / W | 2.62 [2.30, 2.98] | 2.26 [1.98, 2.58] | 1.89 [1.67, 2.15] | 1.50 [1.33, 1.70] | 2.22 [2.05, 2.42] |

The 40 dB verdict is fragile: without any one of four source images or of three seeds it is undecided.

The regressor's lead in snapshot mode (Phase 3) was a lead over B+ and over demosaicing followed by the per-pixel estimate. Against W no lead is detected, even on the sensor it was trained for.

## 5. Changed sensor (14 settings) and pixel patterns (5), flowers

- **W beats B+ in 12 of 14** settings (1.29-1.62) and **D in 13 of 14** (1.56-2.26; one D run each, with D_F's seed variance).
- **Five states only** is where W loses its lead. At 40 dB both networks have the lower error, undecided: D 0.85 [0.62, 1.17], B+ 0.87 [0.74, 1.01]. At 20 dB B+ against W is undecided too (1.02 [0.88, 1.17]) and D loses (1.87 [1.21, 2.90]).
  A guess: with few readings the prior matters more, and a non-Gaussian prior could help. The 20 dB result does not support it.
- **Pixel patterns:** W beats B+ in all five (1.29-1.59) and interpolation in all five (1.05-2.27).
- **DT, the regressor trained separately for each downsampling setting, is the only network with a verdict over W, and the lead is not established.** By the pre-registered rule it wins all three settings:
  0.97 [0.94, 1.00], 0.97 [0.95, 1.00] and 0.91 [0.86, 0.96] (x4 at 60 dB, x8 at 60 dB, x4 at 30 dB). But each is one run, and the rule has no seed variance to add. Three checks made afterwards:
  - its epoch-100 checkpoint gives 1.00 [0.97, 1.04] (undecided), 1.07 [1.03, 1.12] (W better) and 0.95 [0.89, 1.00] (still DT, upper bound 0.9995);
  - with D_F's between-seed variance borrowed, as ruling 2 does for the changed-sensor runs, all three are undecided;
  - each of the two 60 dB verdicts is lost when any one of 12 or 14 source images is left out.

  W is better on 28, 19 and 16 of the 50 cubes. Only x4 at 30 dB looks like a real lead.
- **Two more verdicts are close to the line:** D at 15 states and 20 dB (lower bound 1.004), and D at 5 states and 40 dB, which would read "D" (0.76-0.96) without the borrowed seed variance.

## 6. Predictions 1-7: all seven hold

1. All four main statements "W"; D / W at least 1.4 on flowers everywhere (smallest 1.62). **Holds.**
2. HSI-Drive D / W 1.00-1.25 at 20 dB (1.09), at least 1.15 at 60 dB (1.33). **Holds.**
3. Snapshot: W beats D at 60 dB, undecided at 30 dB, beats B+ at all four SNRs. **Holds.**
4. W beats B+ in at least 12 of 14 changed-sensor settings (exactly 12). **Holds.**
5. W beats B+ in all five pixel patterns. **Holds.**
6. W with the picked prior beats D_M, D_X and B+_M on both datasets. **Holds.**
7. W's 90 % coverage in 0.86-0.95 everywhere (0.896-0.917). **Holds.**

Predictions 1, 2 and 7 were written after the sequential comparison had been seen on the calibration cubes (spec §1), so for them this is a confirmation, not a blind test. For snapshot mode (3) a reviewer's calibration
numbers against D were known. No such look is recorded for 4-6. Predictions 8 and 9 belong to part B and are open.

## 7. What it changes in older conclusions

| Older text | Now |
|---|---|
| "Diffusion beats regression under strong noise, a changed sensor or acquisition mode, or when uncertainty is needed" (HANDOFF §5, the proposed claim of the paper) | True between the two networks on flowers. W beats both, needs no retraining for a new sensor either, and its uncertainty is as well calibrated. Not usable as the claim of a paper |
| "Regression is the upper bound when the measurement is sufficient and the conditions are fixed" (HANDOFF §0, from the noise-free downsampling of Phases 0-2a) | The conditional mean is. In sequential mode at 60 dB the trained regressor has 1.3 times (HSI-Drive) and 1.6 times (flowers) W's error; on downsampling at 60 dB it is close to W (0.97, not established). W was not scored noise-free |
| Snapshot mode on the training sensor remains the regressor's (Phase 3b) | Undecided against W at 30 and 20 dB, behind it at 60 dB and narrowly at 40 dB |
| "A regressor trained for the downsampling pattern wins" | Stands against B+ and interpolation. Against W it is slightly better (3-9 %, one run each, not established) |
| "Widening the data favours diffusion on HSI-Drive" | Stands as a statement about the two networks. W with a picked prior loses nothing on HSI-Drive; on the flowers the three misassigned cubes cost it 5.7 % at 20 dB (2.12 to 2.24 %) and 1.4 % over the four SNRs |

## 8. Limits

- White Gaussian noise of known variance and a known response matrix, all simulated. That is the case W is exact for, given its Gaussian field. All methods are given the same information, but W may lose more on a real sensor.
- Two datasets of 64 x 64 patches and one network size.
- B+ is one training run. Its verdicts are for that run; with D_F's between-seed variance borrowed as a rough check, both main statements stay "W" (lower bounds 1.16 and 1.08), but five single verdicts
  become undecided: flowers at 20 dB, 15 and 10 states at 20 dB, dead_90 and x4 at 30 dB. W would then beat B+ in 10 of 14 changed-sensor settings and 3 of 5 pixel patterns.
  B+ is a mean of 32 draws (20 in section 5's records), worth an estimated 1-3 % of RMSE; no "W" verdict is that close.
- The changed-sensor D runs are single runs.
- W was not run on Phase 3b's five non-Gaussian-noise settings. No claim is made there.
- No correction for the number of single settings. The four main statements were fixed in advance.

## 9. Independent checks

Before the scoring, a review of the code (spec §8) found no error and no unfair advantage of W. After it, a second agent recomputed the report from the raw records with its own statistics code, without having seen this note:

- all 111 contrasts agree (ratio, interval, df, clusters, wins, verdict; largest relative difference 2e-13), and so do the per-seed, per-folder, wrong-prior and coverage values;
- the records compared hold the same 50 cubes, device, mode, SNR, noise and seeds; no NaN; the prior sha in every W record is the one pinned in ruling 4;
- one harmless mismatch: the response matrix of gain_02 differs from the older records' in the last digit (2e-16, `np.exp` against `math.exp`);
- predictions 1-7 hold. Prediction 1's "on flowers at every setting" is read as the five specialist settings, which is what the script tests; it would be false for snapshot or changed-sensor settings.

It pointed out the fragile verdicts, the P022 split of B+ and the per-cube coverage reported above. I recomputed DT's epoch-100 values, the P022 split and the coverage ranges myself.
Three more agents then reviewed this note, HANDOFF and the page against the report and the records; their corrections are in the text.
Not checked by it: the networks and W were not rerun, and which patches the prior was fitted on was not confirmed.

## 10. Why the networks lose, and what is being tested

Hypothesis, not a finding: both contain a per-pixel step. D starts from L, the per-pixel estimate, and has to learn the averaging over neighbours that W has in closed form. B+ starts from noise and is guided by the measurement, but its last
step treats the error of its draws as independent between pixels, which throws the spatial information of the measurement away. Part B tests it: D_W starts from W, B+f's last step uses an error covariance per spatial frequency. The gate for the oral trainings is one of them beating W on the calibration cubes.

## 11. Part B: the repaired networks

**Starting from W makes the regressor better than W on both datasets, and the diffusion prior with the repaired last step is better than W on flowers.** Mean of the four device-1 SNRs, 50 + 50 test cubes:

| Ratio (below 1: the first is more accurate) | Flowers | HSI-Drive |
|---|---|---|
| D_W / W (3 seeds) | **0.924** [0.889, 0.961], 37/50 | **0.802** [0.733, 0.877], 46/50 |
| B+f / W | **0.959** [0.940, 0.979], 35/50 | 1.020 [0.937, 1.111] undecided, 21/50 |
| B+f / D_W | 1.038 [1.005, 1.071], D_W better | 1.272 [1.209, 1.338], D_W better |
| D_W / D | 0.506 [0.452, 0.565] | 0.645 [0.591, 0.704] |
| B+f / B+ | 0.631 [0.606, 0.658] | 0.717 [0.689, 0.745] |

| RMSE, % | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| F: W | 0.66 | 1.05 | 1.46 | 2.12 | 1.73 |
| F: D_W | 0.66 (undecided) | 1.01 | 1.30 | 1.79 | 1.58 |
| F: B+f | 0.69 (W better) | 1.04 (undecided) | 1.34 | 1.88 | 1.56 |
| V: W | 0.72 | 1.16 | 1.50 | 2.04 | 1.59 |
| V: D_W | 0.65 | 0.93 | 1.17 | 1.50 | 1.28 |
| V: B+f | 0.83 (W better) | 1.22 (undecided) | 1.50 (undecided) | 1.82 | 1.50 (undecided) |

Without a remark the network is more accurate than W by the rule of section 3 of the spec.

- **The hypothesis of section 10 holds.** Both networks were limited by a per-pixel step. Nothing else was changed: the same network, loss and schedule for D_W, the same trained prior for B+f. Their errors fall to 51-72 % of the originals'.
- **The gain over W grows with the noise:** from nothing (flowers) or 10 % (HSI-Drive) at 60 dB to 16 % and 27 % at 20 dB.
- **A changed sensor (device 2, not in training):** D_W still beats W, by 9 % and 19 %. On flowers B+f and D_W are level there (0.989 [0.958, 1.021]); that is the only sensor in part B where the diffusion prior has no deficit against the regressor.
- **Between the two networks the regressor is ahead** on both datasets, clearly on HSI-Drive. B+f has one training run, so its verdicts are for that run; the 3.8 % on flowers would not survive a seed variance of a few per cent.
- **Folder P022** (6 flower cubes, training patches in the same folder): D_W / W is 0.76 there and 0.950 [0.917, 0.985] on the other 44; B+f / W 0.87 and 0.972 [0.953, 0.991]. Both verdicts stand on unseen folders, with smaller gains.
- **Every seed** of D_W beats W on the mean of the four SNRs: 0.930, 0.915, 0.928 on flowers, 0.815, 0.806, 0.784 on HSI-Drive. Leaving out one source image or run moves D_W / W to 0.921-0.934 and 0.789-0.823.
- **Uncertainty of B+f:** 90 % coverage 0.895-0.917 at all ten settings. Its CRPS is lower than W's where its RMSE is.

**Predictions 8 and 9: neither holds as written.**

8. "D_W beats W on both datasets over the four SNRs, by 2-15 %." It beats W on both, but by 8 % on flowers and 20 % on HSI-Drive. **Fails** (the size on HSI-Drive was underestimated).
9. "B+f is at least 15 % better than B+ on both datasets and does not beat W on either." The first half holds (37 % and 28 %); on flowers it does beat W, by 4 %. **Fails.**

**Pilot and gate** (`sensor/diag__w1_pilot.json`, calibration cubes, 07:28 UTC): D_W / W 0.954 [0.921, 0.988] and 0.846 [0.812, 0.882], B+f / W 0.979 [0.956, 1.003] and 1.105 [1.060, 1.151]. The gate is open by D_W on both datasets. The oral trainings stay paused by the user's decision;
their spec has to be revised first, with W and D_W as baselines.

**Check.** I recomputed the six main comparisons and the leave-one-cluster-out ranges from the 40 raw records with separate code: ratios and intervals agree to four digits; all records of a setting hold the same cubes, device and SNR, and the W inside D_W's records equals part A's.

**What follows.** The statement of section 1 is now: a classical spatial filter beats the original networks, and a regressor that starts from it beats the filter. For diffusion the consequence is Phase 5 (`docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md`): a prior centred on W's field
instead of a repaired last step.
