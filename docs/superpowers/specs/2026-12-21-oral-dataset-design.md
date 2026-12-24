# Phase 4: a third, biomedical dataset (ODSI-DB) — does "diffusion wins in strong noise" carry over, and does one model serve three datasets?

Written and committed before the patches of this phase were cut, before any model was trained and before any result on an oral test
patch existed. The user chose the dataset on 2026-12-21 ("按你的推荐做吧", after a comparison of ODSI-DB, Hyper-Skin and UMINHO-HSFD).

## 1. Questions

- **Part 1.** Who is better, the guided prior B+ or the regressor D, on real oral tissue (teeth, gums, mucosa, skin)? The two earlier datasets
  differ (post hoc summary `sensor/diag__p3f_who_better.json`, one diffusion run per dataset): on flowers B+ is better at every SNR except
  40 dB (undecided), by 21-33 % at 30 and 20 dB, 3.5 % at 60 dB, and on the changed sensor; on HSI-Drive D is better at 60 and 40 dB and the
  rest is undecided. In both, B+ / D falls as the noise grows (point estimates).
- **Part 2.** With three datasets in one model, which of the two loses less, and which is better as the single model?

## 2. Data

ODSI-DB (Hyttinen et al., Applied Sciences 10(20):7246, 2020; Zenodo 13980878, CC BY-NC-SA 4.0): 316 oral and dental reflectance images of
30 persons. The archive's md5 equals the published one. Images and patches stay on disk; the repository gets file names only.

- **Camera.** Only the 171 Specim IQ images are used (204 bands, 397-1004 nm, all bands of a line taken at once). The 145 Nuance EX images are
  left out: their bands were taken one after another and registered afterwards, and some of their sessions carry the same recorded
  values as Specim sessions, so persons may repeat across the cameras. The 16 fisheye images are left out as well: another optic, and none of
  them has a session record, so their persons cannot be kept apart from the others. One of the rest is an exact
  copy of another (`ed5c39e0_top_2` = `54736f24_top_1`, every band) and is dropped. 154 images remain.
- **Bands.** Resampled **by wavelength** to the project's band axis, `linspace(451, 855, 31)` nm: each output band is the mean of the camera
  bands inside its 13.5 nm bin. (HSI-Drive's bands were placed by index.) Correction: when I listed candidate datasets for the user I
  asked for 400-700 nm. That was wrong, the axis is 451-855 nm. The choice of ODSI-DB is not affected (it covers the axis).
- **Person groups.** The database names no subject. Images with the same date and the same recorded values (blood pressure, pulse, oxygen
  saturation, before and after imaging) are one session. Two sessions are merged if they may be one person: on the same date when a session
  of that date lacks a blood-pressure record, or on any dates when they share a recorded blood-pressure-and-pulse value. This gives **13
  groups** of 4 to 27 images. The recorded values are used in memory only; no list or record holds them or a date.
- **Patches.** 64 x 64 at positions at most 32 pixels apart. A patch is kept if at most 1 % of the camera's values are at full scale and the
  estimated noise of the resampled patch is at most 1 % of its range. The second limit is the upper end of the flower calibration cubes (their
  median is 0.70 %, HSI-Drive's 0.34 %, the oral patches' 0.22 %). A count on all images, before the split and without any model, gives
  29,262 of 30,575 patches kept.
- **Normalisation, sensor, noise** and the training family are those of Phases 3 and 3d (every patch min-max to [0, 1]; device 1, 30 states; the
  same sigma for a given SNR).
- **Three-fold cross-validation over the groups.** 13 groups are too few for one split, so every group is a test group in exactly one fold
  (4 or 5 per fold). Two of a fold's other groups are its monitoring / calibration groups, the remaining 6 or 7 train. Seeded (seed 0).
  Per fold: 9,000 training, 800 monitoring, 68 calibration and 50 test patches (cycling over the groups and their images); 150 test patches in all.

Code: `scripts/sensor/make_oral_domain.py`. Flowers (F) and HSI-Drive (V) keep their lists of Phase 3d.

## 3. Networks

| Name | Trained on | Linear prior | Runs |
|---|---|---|---|
| D_O, B_O | the fold's oral patches | fitted on them | 3 folds x seeds 42, 43, 44 = 9 each |
| D_X3 | F + V + the fold's oral patches (27,000 per epoch) | mixture of the three single-dataset priors, weights 1/3 | one per fold, seed 42 + fold |
| B_M3 | the same | pooled moments of equally many pixels of the three | one per fold, seed 42 + fold |

- Networks, losses, batch size, learning rate and 100 epochs are those of D_V, B_V, D_X and B_M (checked by `check_run_args.py`; only seed, prior,
  config, lists, directory and GPU may differ). No network is told the dataset.
- D: the epoch with the lowest monitoring loss. B: epoch 100, as before. With so few persons B_O could over-fit unnoticed, so the report of part 1
  gives each B_O run's monitoring loss at epoch 100 over its lowest one. If that exceeds 1.05 for any run, O1 is flagged and the flagged runs'
  best saved epoch (of 25, 50, 90, 100) is evaluated as well, reported next to O1. B+: the Phase 3b posterior draw, one kernel per prior network fitted on that
  fold's calibration patches (joint: the calibration cubes of all three datasets) at 20 dB, K = 8; evaluation with K = 32 draws and 50 steps.
- The joint regressor is D_X3 (mixture prior), the better joint regressor on HSI-Drive so far. A pooled-prior regressor (D_M) is not trained.
- Networks that never saw an oral image, scored on the 150 oral test patches: D_F, D_M, D_X (seeds 42-47), D_V (42, 43), B+_F and B+_M.

## 4. Evaluation

Settings, metric and records as in Phase 3d: device 1 sequential at 60, 40, 30 and 20 dB, device 2 sequential at 30 dB; RMSE in % of the
range of each point estimate (B+: mean of the draws). CRPS and 90 % coverage of B+ are reported, not judged.

Every contrast is a log ratio of RMSEs per patch, averaged over patches, then runs, then folds. The squared SE is the sum of:

- **persons:** the clustered variance over all test patches with the group as the cluster (oral: 13 clusters; F: source image; V: recording run);
- **specialist runs:** s^2 / 9 with s^2 the pooled variance between the three seeds of a fold, of the same contrast (6 df);
- **joint runs:** s_J^2 / 3 (2 df). Each fold has one joint run, so s_J^2 cannot come from the oral patches: it is the variance between the
  three joint runs on the flower and on the HSI-Drive test cubes (the same cubes for all three), averaged over the two datasets. This assumes that the
  joint runs vary on oral patches as they do on F and V. (The earlier joint regressors' SDs were alike on F and V: D_M 0.050 / 0.053, D_X
  0.024 / 0.028; the specialists' were 0.106 and 0.054.) Reported as a check: the intervals with the specialists' s^2 / 3 instead.

95 % t intervals with Welch-Satterthwaite df. The verdicts:

- **O1, which specialist is better:** per setting, r(B+_O / D_O): "diffusion" if the interval is below 1, "regression" if above 1; otherwise
  "equal within 5 %" if it lies inside (1/1.05, 1.05), else "undecided".
- **O1b (main question of part 1), does B+ gain on D as the noise grows:** (B+_O / D_O at 20 dB) / (B+_O / D_O at 60 dB), taken per patch and run:
  "diffusion gains with noise" if the interval is below 1, "regression gains with noise" if above 1, else "no detectable trend".
- **The outcome's name** from O1 at 20 and 60 dB: *flower-like* (20 dB diffusion, 60 dB not regression), *HSI-Drive-like* (60 dB regression, 20 dB not
  diffusion), *crossing* (20 dB diffusion and 60 dB regression), else *neither*.
- **O2, does a joint network keep the oral specialist's accuracy:** D_X3 / D_O and B+_M3 / B+_O per device-1 SNR: "yes" if the upper end is at most
  1.05, "no" if the lower end is above 1.05, else "undecided". Over the four SNRs: "no" if any is no, "yes" if all are yes. O2 favours the
  method whose runs vary less, so the two answers are not a comparison of the methods; that is O3.
- **O3 (main question of part 2), does widening to three datasets favour diffusion on the oral images:** (B+_M3 / D_X3) / (B+_O / D_O), averaged over the four
  SNRs: "diffusion gains" if the interval is below 1, "regression gains" if above 1, else "no detectable change".
- **O4, which is better as the single model for three datasets:** r(B+_M3 / D_X3) per dataset and setting, with O1's verdicts. On F and V the three joint
  runs are three replicates on the same cubes (SD / sqrt 3, 2 df, the interval of the flower-seeds spec). No overall verdict is formed.
- **O5, what the third dataset costs on the first two:** D_X3 (3 runs) against D_X (its six runs, seeds 42-47, known records) on F and V, runs unpaired
  (each side's variance / its number of runs), with O2's rule and O2's way of combining the four SNRs. Reported as a check: paired by seed 42-44.

Everything else is reported, not judged: values at settings a rule does not name (device 2 in O2, O3 and O5; SNR means), B+_M3 / B+_M (B_M has one run),
every network of section 3's last item against the oral specialist of its kind, D_O and B+_O against the linear estimate L, and for every oral contrast
the interval from the three folds' values alone (2 df). Every half-width is printed.

**"Undecided" is the expected answer when there is no difference.** Simulated at a person SD of 0.10: with truly equal methods "equal within
5 %" is reached in at most 1 % of the cases. With the script's own functions (3,000 draws each) the 95 % intervals cover the truth in 95-97 %, and a
true 10 % effect is detected with this probability:

| Seed SD / joint-run SD | O1, one setting | O3 | O4 on the oral patches |
|---|---|---|---|
| 0.02 / 0.02 | 0.89 | 0.76 | 0.82 |
| 0.05 / 0.03 | 0.81 | 0.62 | 0.72 |
| 0.10 / 0.04 | 0.55 | 0.41 | 0.64 |

Two reports, each written once: `sensor/report__p4_oral_specialists.json` (part 1), `sensor/report__p4_three_datasets.json` (part 2). Part 2 is run
as written whatever part 1 shows. Code: `scripts/sensor/compare_oral_domain.py`, `scripts/sensor/queue_oral_domain.py`.

## 5. Predictions

Graded in the reports.

1. O1b: "diffusion gains with noise", with B+_O / D_O between 1.00 and 1.20 at 60 dB and between 0.80 and 0.97 at 20 dB.
2. O1, device 2: "diffusion", ratio at most 0.85.
3. The SD between seeds (SNR-averaged log RMSE) is 0.02-0.06 for D_O and at most 0.02 for B+_O.
4. Networks that never saw an oral image are at least 1.5 times worse than the oral specialists at every setting, B+ as well as D; those trained
   on two datasets are less bad than those trained on flowers only.
5. O2, averaged over the SNRs: D_X3 / D_O between 1.05 and 1.25, B+_M3 / B+_O between 0.97 and 1.05.
6. O3: the ratio lies between 0.80 and 0.97. Whether the interval excludes 1 is open.
7. O5: D_X3 / D_X, averaged over the SNRs, lies between 0.95 and 1.05 on both F and V.

My record on this kind of prediction is poor (3d: both main ones failed; 3e: all four; flower seeds: two of six held).

## 6. Limits known in advance

- 13 person groups; the groups are inferred, not given. One person imaged on two dates with different recorded values would be two groups and
  could be in training and test. The metadata cannot exclude this. It would flatter D and B alike.
- O3 is weak: its half-width is about 0.12 (log) at person SD 0.10, a specialist seed SD of 0.10 and a joint one of 0.04, and the comparable
  effect on HSI-Drive was about 10 %. A real effect of that size will often stay undecided.
- The seeds of one fold share the training persons, the two monitoring persons (D's epoch) and the calibration patches (B+'s kernel). That common
  part is in neither variance term. If its SD were 0.05, the 95 % intervals of O1 would cover the truth in about 90 % of the cases. The unjudged
  three-fold interval shows whether it matters.
- The folds' training sets overlap (as in any cross-validation), so the folds are not fully independent; the SE ignores this.
- The reflectance is relative (a flat grey reference), and the sensor's wavelength axis is the project's assumed one. Everything is simulated
  from the images; no real sensor reading exists.
- Inherited: the flower monitoring cubes come from the same source images as the flower test cubes (training and calibration share none). They only
  choose the epoch of the regressors, for D_X and D_X3 alike.
- D_V has two seeds and B_F, B_V, B_M one, so statements about F and V against their specialists are not part of the verdicts.

## 7. Cost

24 trainings: 18 of about 5.5 h and 6 of about 16 h on one GPU each (timed on trial data), then about 65 GPU hours of evaluation. On the six free
GPUs about 45 h; part 1's report after about 21 h.

## 8. Rulings

1. (2026-12-21, before any training) The user paused the launch and asked for an independent review of the design. It found that a spatial-spectral linear estimate, which this spec
   does not contain, beats both networks on the calibration cubes of the earlier datasets. No network of this spec is trained until the spec
   `2026-12-21-spatial-linear-baseline-design.md` has run and this one is revised. The review and my check of it also scored that estimate and L on this phase's *calibration* patches
   (0.6-0.7 % against 1.7-1.8 % at 30 dB); no oral test patch was scored.
2. (2026-12-24) A correction: the sentence "No test patch was scored" below, and the end of ruling 1, are wrong for the trial build. A code check on 2026-12-21 scored four patches of its fold 0 test list. No network
   was trained on oral patches for a result and nothing was chosen from those scores. The build of Phase 6 draws the test lists again without these four and without every other oral patch scored so far.
   Sections 3 to 5 of this spec are replaced by `2026-12-23-one-model-three-datasets-design.md`.

Before this spec was committed: (a) the domain was built once in a temporary directory to test the code, and three trainings of a few
hundred steps and one tiny end-to-end run (64 training files, one epoch) were made on it; the end-to-end run scored six *calibration* patches of
fold 0 (linear estimate 1.81 % at 30 dB). No test patch was scored. (b) An independent review changed sections 3 to 6: a third seed for the
specialists, the trend O1b in place of a pattern rule that the flowers themselves would have failed, the joint runs' own variance in O2-O4, six D_X seeds
in O5, the over-fitting check, and two stated limits. A second review checked the code (no error in numbers, no leak) and found the duplicate
image and two faults of the queue, all fixed.
