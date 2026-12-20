# Phase 3d — one model for the flower cubes and HSI-Drive: Results

Spec and pre-registration: `docs/superpowers/specs/2026-12-17-two-dataset-design.md` (committed as 207911b before any
model of this phase was trained; rulings 1 and 2 before training). Results of 2026-12-18, report
`sensor/report__p3d_two_domains.json` (written once).

Conventions: RMSE in % of the [0, 1] range; 50 flower test cubes (F, 45 source images) and 50 HSI-Drive test patches
(V, 47 images of 12 recording runs); a ratio is exp(mean over cubes of the log ratio), "± SE" its clustered SE on the
log scale (F by source image, V by run), a decision is taken at 2 SE. Device 1, sequential mode, unless device 2 is
named (a sensor no network was trained on).

**D** is the regressor, **B⁺** the unconditional diffusion prior guided by the measurement operator, with the Phase 3b
posterior draw (mean of K = 32 draws, 50 steps), **L** the linear MMSE with the model's Gaussian prior, which is also the
centre the regressor starts from. Subscripts: F and V are the specialists (trained on one domain), M the models
trained on both (9,000 + 9,000 patches per epoch, no domain label).

## 1. Result

1. **One regressor for both domains is worse than the specialists** (Q1: no). The joint regressor's error is 4–25 %
   higher on the flowers and 7–46 % higher on HSI-Drive, more at low SNR.
2. **The joint diffusion prior loses almost nothing**: −3 to +9 % on the flowers, +2 to +4 % on HSI-Drive (none of the
   four HSI-Drive differences reaches 2 SE).
3. **So the widening moves the comparison towards diffusion** (Q2: diffusion gains on both domains, B⁺ / D falls by
   11 % on F and 20 % on V). The whole movement is the regressor getting worse, not the prior getting better. This holds
   for this regressor's parametrisation; by §9.4 it is not supported beyond it until a better-centred joint regressor is
   tried.
4. **As the single model for both** (Q3): B⁺ is better from 40 dB down on the flowers and from 30 dB down on HSI-Drive,
   and on device 2; at 60 dB the regressor ties on the flowers and is 18 % better on HSI-Drive.
5. **Why the joint regressor loses: the pooled prior and the mixing, about half each** (§9, the control added on
   2026-12-19). A regressor trained on one domain with the pooled prior (its linear centre and its scale map) already
   loses 9 % (F) and 15 % (V); adding the second domain costs another 6 % and 12 %. Both parts are 7-11 SE from zero.
   The pre-registered rule calls both domains "mostly the centre" (share 0.59 and 0.54), by a margin far below the
   seed-to-seed variation seen in this project, so which part is larger is not established.

(Since the evening of 2026-12-19, §10: the answers to Q1 and Q2 are unchanged on two seeds, and a mixture-prior joint
regressor also loses. By the seed repeat's yardstick, applied post hoc, items 1 and 3 are established on HSI-Drive. On the
flowers, item 1 holds at 40 dB and is borderline elsewhere, and item 3 points the same way but is within the regressors'
seed variation. Several statements of §9 do not survive two seeds.)

## 2. The numbers

| test domain | setting | L_spec / D_spec / B⁺_spec | L_M / D_M / B⁺_M | D_M / D_spec ± SE (log) | B⁺_M / B⁺_spec ± SE (log) | B⁺_M / D_M ± SE (log) | B⁺_spec / D_spec ± SE (log) |
|---|---|---|---|---|---|---|---|
| F | 60 dB | 1.074 / 1.055 / 1.039 | 1.282 / 1.095 / 1.132 | 1.040 (+0.039 ± 0.016) | 1.090 (+0.087 ± 0.013) | 1.031 (+0.030 ± 0.020) | 0.984 (−0.017 ± 0.013) |
| F | 40 dB | 2.604 / 1.815 / 1.868 | 3.596 / 2.148 / 1.843 | 1.200 (+0.183 ± 0.020) | 0.983 (−0.017 ± 0.013) | 0.850 (−0.162 ± 0.017) | 1.039 (+0.038 ± 0.014) |
| F | 30 dB | 4.109 / 2.435 / 2.227 | 5.216 / 2.741 / 2.154 | 1.132 (+0.124 ± 0.013) | 0.967 (−0.034 ± 0.015) | 0.777 (−0.253 ± 0.017) | 0.910 (−0.095 ± 0.017) |
| F | 20 dB | 6.314 / 3.080 / 2.861 | 7.269 / 3.804 / 3.022 | 1.246 (+0.220 ± 0.015) | 1.058 (+0.056 ± 0.023) | 0.769 (−0.263 ± 0.037) | 0.905 (−0.099 ± 0.029) |
| F | device 2, 30 dB | 5.000 / 3.992 / 2.546 | 5.657 / 4.621 / 2.364 | 1.157 (+0.146 ± 0.018) | 0.924 (−0.079 ± 0.016) | 0.505 (−0.682 ± 0.041) | 0.632 (−0.458 ± 0.039) |
| V | 60 dB | 1.279 / 1.067 / 1.287 | 1.537 / 1.112 / 1.312 | 1.071 (+0.069 ± 0.022) | 1.020 (+0.019 ± 0.029) | 1.184 (+0.169 ± 0.031) | 1.244 (+0.219 ± 0.028) |
| V | 40 dB | 2.445 / 1.768 / 2.065 | 3.368 / 2.149 / 2.104 | 1.298 (+0.261 ± 0.032) | 1.040 (+0.040 ± 0.025) | 0.950 (−0.052 ± 0.031) | 1.185 (+0.170 ± 0.027) |
| V | 30 dB | 3.089 / 2.085 / 2.307 | 4.640 / 2.616 / 2.370 | 1.331 (+0.286 ± 0.031) | 1.037 (+0.037 ± 0.044) | 0.863 (−0.147 ± 0.046) | 1.108 (+0.102 ± 0.034) |
| V | 20 dB | 4.267 / 2.561 / 2.374 | 7.035 / 3.592 / 2.397 | 1.464 (+0.381 ± 0.032) | 1.027 (+0.027 ± 0.027) | 0.634 (−0.456 ± 0.044) | 0.903 (−0.102 ± 0.037) |
| V | device 2, 30 dB | 3.327 / 2.464 / 2.218 | 5.431 / 3.974 / 2.351 | 1.705 (+0.533 ± 0.049) | 1.079 (+0.076 ± 0.037) | 0.560 (−0.581 ± 0.069) | 0.884 (−0.124 ± 0.044) |

(Means over the 50 cubes; the ratios are geometric means of per-cube ratios, so they differ a little from ratios of the
means.)

B⁺'s 90 % coverage is 0.89–0.95 for every model on a domain it was trained on (CRPS in the report).

## 3. The pre-registered questions

**Q1, does one regressor serve both?** Rule: yes if log(D_M / D_spec) + 2 SE ≤ log 1.05 in all eight device-1 cells, no
if any cell has log − 2 SE > log 1.05.

| | 60 dB | 40 dB | 30 dB | 20 dB |
|---|---|---|---|---|
| F | 1.040, undecided | 1.200, no | 1.132, no | 1.246, no |
| V | 1.071, undecided | 1.298, no | 1.331, no | 1.464, no |

**Answer: no.** (Device 2 at 30 dB, reported only: 1.157 on F, 1.705 on V.)

**Q2, does widening favour diffusion?** delta = log(B⁺_M / D_M) − log(B⁺_spec / D_spec), per cube averaged over the four
device-1 SNRs.

| | delta ± SE | ratio | verdict | the regressor's part: log(D_M / D_spec) | the prior's part: log(B⁺_M / B⁺_spec) |
|---|---|---|---|---|---|
| F | −0.119 ± 0.017 | 0.888 | diffusion gains | +0.141 ± 0.012 | +0.023 ± 0.011 |
| V | −0.218 ± 0.035 | 0.804 | diffusion gains | +0.249 ± 0.027 | +0.031 ± 0.027 |

(The two parts are a decomposition added after the fact: delta = prior's part − regressor's part.)

**Q3, which is better as the single model for both?** B⁺_M against D_M at 2 SE.

| | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| F | tie (1.031) | diffusion (0.850) | diffusion (0.777) | diffusion (0.769) | diffusion (0.505) |
| V | **regression** (1.184) | tie (0.950) | diffusion (0.863) | diffusion (0.634) | diffusion (0.560) |

For comparison, the specialists by the same rule (not a pre-registered clause): F tie / regression / diffusion /
diffusion / diffusion (0.984, 1.039, 0.910, 0.905, 0.632); V **regression / regression / regression** / diffusion /
diffusion (1.244, 1.185, 1.108, 0.903, 0.884). On HSI-Drive alone the regressor is the better model down to 30 dB.

**Specialists on the domain they never saw** (the flower models on HSI-Drive patches):

| setting | L / D / B⁺ | D_F / D_V | B⁺_F / B⁺_V | B⁺_F cov90 |
|---|---|---|---|---|
| 60 dB | 4.044 / 4.312 / 7.014 | 4.17 | 5.02 | 0.29 |
| 40 dB | 9.532 / 8.624 / 9.503 | 4.67 | 4.52 | 0.41 |
| 30 dB | 12.741 / 11.478 / 10.465 | 5.53 | 4.59 | 0.46 |
| 20 dB | 13.984 / 13.021 / 12.042 | 5.10 | 5.22 | 0.41 |
| device 2, 30 dB | 11.585 / 9.821 / 10.768 | 4.02 | 4.97 | 0.45 |

A prior from the wrong dataset fails as badly as a regressor from the wrong dataset, and its 90 % intervals cover
29–46 % of the truth. B⁺'s "no retraining" covers a changed sensor, not a changed scene distribution.

## 4. The predictions (spec §5)

| | prediction | outcome |
|---|---|---|
| 1 | Q1 yes: D_M / D_F in 1.00–1.05, D_M / D_V in 0.95–1.05 | **failed.** 1.04–1.25 on F, 1.07–1.46 on V; only F at 60 dB is in the range |
| 2 | Q2: no change larger than 5 % | **failed.** −11 % on F, −20 % on V |
| 3 | Q3 on F as in Phase 3: within 5 % at 60 and 40 dB, B⁺ better at 30 and 20 dB, clearly better on device 2 | held at 60, 30, 20 dB and device 2; **failed at 40 dB** (B⁺ 15 % better) |
| 4 | Q3 on V: the same order as on F | partly. B⁺ gains with noise on both, but on V the regressor is better at 60 dB and 40 dB is a tie |
| 5 | the flower specialists on V at least 1.5 times worse at 30 and 20 dB, B⁺ as well as D | held, by far: 4.6–5.5 times |

The expectation behind predictions 1 and 2, written in the spec (§1), was that the conditional mean under the mixed
distribution is still the optimal point estimate, so a regressor should not lose by seeing two domains. That argument
is about the optimum; the trained joint regressor is 4–46 % from its specialists. The control of §9 shows that about
half of that gap appears with one domain only, from the pooled Gaussian prior; the cost of seeing two domains (the mixing
part) is 6 % (F) and 12 % (V), still not zero.

## 5. What is and is not shown

- **Shown:** with this repository's recipe, at one seed and one network size, the regressor trained on both domains is
  worse than either specialist while the diffusion prior trained on both is not, and so the SNR from which B⁺ is the
  better model moves up (F: 30 → 40 dB; V: 20 → 30 dB).
- **Not shown: why.** The regressor does not see the readings directly. Its input is the linear MMSE estimate under one
  Gaussian prior, and its target is the residual from it. A single Gaussian fits the two-domain mixture badly: the
  joint model's linear estimate is 15–38 % worse than the specialist's on F and 20–65 % worse on V at the four
  device-1 SNRs (ratios of the mean errors in the L columns above; as geometric means of per-cube ratios 1.15–1.37
  and 1.19–1.68), and the regressor recovers only part of that. The diffusion prior has no
  such centre. Two readings are open:
  (a) the loss comes from the pooled linear centre, a design choice that a different centre (a two-component mixture,
  or none) might remove; (b) one network of this size covers two domains less well as a regressor than as a denoiser.
  Per cube, the regressor's loss and the centre's loss are correlated on V (r = +0.50 to +0.76 over the five settings)
  and not consistently on F (−0.41 to +0.43); this was looked at after the fact and does not decide between (a) and (b).
  (Since 2026-12-19, §9: both readings contribute. The pooled prior, centre and scale map together, and the mixing each
  account for about half of the joint regressor's loss; which is larger is not established.)
- **A control that would separate them**: specialists trained on one domain but centred on the pooled prior. It was
  pre-registered afterwards (spec §8) and trained on 2026-12-18/19. Result (§9): both readings contribute, about half
  each; the pre-registered verdict "mostly the centre" holds only by a margin below seed variation.
- The training itself gives no sign of a fault: no skipped step, the joint runs see each domain as often as the
  specialists (2,250 against 1,125 steps per epoch), the selected epochs are late in all three regressors (85, 98, 99)
  and the training arguments of the new runs differ from the Phase 3 runs only in data, prior and config.

## 6. Checks

- All Q1 / Q2 / Q3 values, SEs and the cell means were recomputed from the 50 records with separate code: equal to the
  report (largest difference 1e-17).
- Every pair of records compared has the same sigma, the same response matrix and the same ordered file list; sigma at
  a given SNR is the same on F and V (the Phase 3 `P_y`).
- Provenance per model as specified: D_F epoch 85, D_V epoch 98, D_M epoch 99 (each the lowest monitoring loss in its
  log), priors at epoch 100, kernels `b_kernel.npz`, `b_kernel_drive.npz`, `b_kernel_flower_drive.npz`, K = 32, 50 steps.
- Splits: the V test patches share no recording run with training, monitoring or calibration patches; no F test cube
  and none of their 45 source images is in the joint training list; the joint training list is 9,000 + 9,000 files, its
  HSI-Drive half identical to the V specialist's.

## 7. Limits

One seed per network, one network size, 100 epochs. Two datasets are a small widening. V has 12 test runs (36 for
training), its "truth" contains the camera's noise, and its 25 bands sit on the project's axis by index, so V is a
second distribution of spectra for the simulated sensor, not real driving spectra. HSI-Drive v1.1 only (276 images);
v2 was not used. The flower specialists are the Phase 3 networks, trained by the same code at an earlier commit.

## 8. Provenance

Records `sensor/eval/p3d_{F_on_V,V_on_V,M_on_F,M_on_V}_{device1_60,…,device2_30}_{main,Bp}.json` (40 files, evaluated
from a frozen export of a12d116); the flower specialists on flower cubes are the Phase 3 / 3b records
`e1_dev1_seq_*`, `e2_device2_sequential_30_*`. Training code 27a0e15. Checkpoints (not in git) under
`runs/{regress_fam_l1,uncond_x0}_{drive,flowerdrive}_b64/`. Training curves: wandb project `Diffu_HSI`.

## 9. Addendum of 2026-12-19: the centre control

Pre-registration: spec §8 (commit 18ae9bf, before either network was trained). Code 584b211 (committed before either
training finished); report `sensor/report__p3d_centre_control.json` (written once by the queue). Two regressors trained
like D_V and D_M but on one domain each with the pooled prior: D_F|P (`runs/regress_fam_l1_flower_pooledprior_b64`,
epoch 96 by monitoring loss) and D_V|P (`runs/regress_fam_l1_drive_pooledprior_b64`, epoch 99), 5.3 GPU-hours each, no
skipped step. The pooled prior replaces two things at once: the linear centre (D's input) and the scale map (the
posterior std that D's input carries and its L1 target is divided by). Spec §8.1 names both; "centre" below means both.
Per cube, C = log(D_control / D_spec) is the centre part, X = log(D_M / D_control) the mixing part, T = C + X the
total of §3.

### 9.1 Result

| domain | T (D_M / D_spec) | C (D_control / D_spec) | X (D_M / D_control) | share = C / T, 95 % cluster-bootstrap interval | verdict |
|---|---|---|---|---|---|
| F | 1.152 (+0.141 ± 0.012) | 1.087 (+0.083 ± 0.010) | 1.060 (+0.058 ± 0.007) | 0.587 [0.5036, 0.6679] | centre |
| V | 1.283 (+0.249 ± 0.027) | 1.145 (+0.136 ± 0.018) | 1.120 (+0.114 ± 0.011) | 0.544 [0.5018, 0.5799] | centre |

(Each cube's log ratios averaged over the four device-1 SNRs; ratio = exp of the mean, ± its clustered SE.)

**What is robust:** both parts are large and clearly positive (C and X are 7-11 SE from zero on both domains), and
prediction 1 failed by more than any plausible noise (§9.3).

**What is not:** the pre-registered verdict "mostly the centre". The interval's lower end is 0.0036 (F) and 0.0018 (V)
above 0.5. A uniform 0.05 % (F) or 0.04 % (V) lower error of the control turns the verdict into "both"; 1.2 % and 1.1 %
put the point share below one half. The interval covers the sampling of test cubes, not retraining. No sensor regressor
of this project was ever trained twice. The only seed repeat with per-network test records is the B-track regressor of
another task (near noise-free ×4 spatial down-sampling, seeds 42 and 43). On these same 50 F test cubes it differs by
1.6 % at its selected epoch (mean per-cube log ratio −0.0164 ± 0.0061) and by 0.4 % at epoch 100 (0.5 % on all 200 gate
cubes at the selected epoch). All of these exceed the first margin (0.05 % / 0.04 %); only the 1.6 % exceeds the second
(1.2 % / 1.1 %). It gives the order of magnitude only. Several equally reasonable aggregations, not pre-registered, give
"both": the ratio of mean RMSEs per SNR (F 0.577 [0.480, 0.668], V 0.482 [0.394, 0.543]), a cube-level bootstrap on V
([0.471, 0.603]), and leaving out one of the four SNRs (three of four cases on each domain). Others do not: the standard
few-cluster corrections on V's 12 runs put its lower end at about 0.5 (0.498 to 0.503 across the corrections and
bootstrap seeds). The fair reading is: the pooled prior and the mixing each account for about
half of the joint regressor's loss; which one is larger is not established.

### 9.2 Per setting (reported, not judged)

| setting | D: spec / control / joint | L: specialist's prior / pooled prior | C: control / spec | X: joint / control | T |
|---|---|---|---|---|---|
| F 60 dB | 1.055 / 1.093 / 1.095 | 1.074 / 1.282 | 1.032 (+0.031 ± 0.014) | 1.008 (+0.008 ± 0.017) | 1.040 |
| F 40 dB | 1.815 / 2.045 / 2.148 | 2.604 / 3.596 | 1.141 (+0.132 ± 0.016) | 1.052 (+0.051 ± 0.010) | 1.200 |
| F 30 dB | 2.435 / 2.524 / 2.741 | 4.109 / 5.216 | 1.043 (+0.042 ± 0.010) | 1.085 (+0.082 ± 0.011) | 1.132 |
| F 20 dB | 3.080 / 3.465 / 3.804 | 6.314 / 7.269 | 1.135 (+0.126 ± 0.016) | 1.098 (+0.093 ± 0.008) | 1.246 |
| F device 2, 30 dB | 3.992 / 4.597 / 4.621 | 5.000 / 5.657 | 1.148 (+0.138 ± 0.013) | 1.008 (+0.008 ± 0.012) | 1.157 |
| V 60 dB | 1.067 / 0.995 / 1.112 | 1.279 / 1.537 | **0.954** (−0.047 ± 0.013) | 1.123 (+0.116 ± 0.014) | 1.071 |
| V 40 dB | 1.768 / 1.961 / 2.149 | 2.445 / 3.368 | 1.169 (+0.156 ± 0.023) | 1.110 (+0.104 ± 0.012) | 1.298 |
| V 30 dB | 2.085 / 2.411 / 2.616 | 3.089 / 4.640 | 1.214 (+0.194 ± 0.023) | 1.097 (+0.092 ± 0.012) | 1.331 |
| V 20 dB | 2.561 / 3.148 / 3.592 | 4.267 / 7.035 | 1.271 (+0.240 ± 0.025) | 1.152 (+0.141 ± 0.012) | 1.464 |
| V device 2, 30 dB | 2.464 / 3.768 / 3.974 | 3.327 / 5.431 | 1.613 (+0.478 ± 0.043) | 1.056 (+0.055 ± 0.018) | 1.705 |

- **V at 60 dB:** the control is 5 % better than the V specialist (geometric mean of per-cube ratios; 6.7 % by mean RMSE), in 35 of 50
  cubes and with mean C < 0 in 11 of 12 runs, although its linear estimate is worse in 47 of 50 cubes. So it is a
  property of the trained network, not test-cube noise, and not a better centre. A candidate mechanism, untested: the
  scale map. In sequential mode it is a per-band constant per SNR that divides the L1 target, so it sets how training
  weights each SNR. The ratio of mean 1/s at 60 dB to that at 20 dB (64 bands) is 3.5 under the V prior and 5.5 under the
  pooled prior (5.4 under the F prior): the pooled prior shifts V's training towards high SNR, which fits a gain at 60 dB
  and a C that grows as the SNR falls (−0.047, +0.156, +0.194, +0.240). Retraining variation is not excluded. Post hoc,
  without the 60 dB cell V's share would be 0.636 [0.597, 0.673] and F's 0.571 [0.485, 0.642]; leaving out any other
  single SNR gives "both" on V.
- **F's C is irregular across SNR** (40 dB +0.132, 30 dB +0.042). Against the fixed reference B⁺_F, mean log(D / B⁺_F)
  at 60/40/30/20 dB is +0.017 / −0.038 / +0.095 / +0.099 for D_F (with −0.025 at 50 dB), but smooth for D_F|P
  (+0.048 / +0.094 / +0.137 / +0.226) and D_M (+0.056 / +0.145 / +0.219 / +0.319). The irregularity is the specialist's;
  with one run its cause cannot be identified.
- On device 2 (no network trained on it) nearly all of the loss is the centre's.

### 9.3 The predictions of spec §8.4

| | prediction | outcome |
|---|---|---|
| 1 | mostly the mixing (share < 0.5) on both domains, D_control / D_spec ≤ 1.10 (F) and ≤ 1.15 (V) at every device-1 SNR | **failed**: share 0.59 / 0.54; the ratio reaches 1.14 (F, 40 dB) and 1.27 (V, 20 dB) |
| 2 | C largest at 20 dB on both domains | V yes. F formally no: C at 40 dB exceeds C at 20 dB by 0.006 ± 0.015 (a tie) |

The reasoning behind prediction 1, that a network seeing one domain learns that domain's prior on top of a wider
centre, did not hold for this recipe: the same network, data and training length lose 9-15 % when the centre and scale
map come from the pooled prior.

### 9.4 What it means for "widening favours diffusion"

About half of the joint regressor's loss (T), and so a large part of the Phase 3d movement towards diffusion, comes
from this regressor's parametrisation: its input and its training target both depend on one Gaussian prior, which fits
two domains badly. Whether a better-designed joint
regressor (a mixture-prior centre, or none) still loses to the diffusion prior was not tested. The mixing part alone (post hoc comparison: 6 % on F, 12 % on V)
is larger than the diffusion prior's own joint loss (2 %, 3 %).

Post hoc arithmetic, not a result: if the joint regressor lost only X, Q2's delta (prior's joint loss − X, four device-1
SNRs) would be −0.036 ± 0.014 on F and −0.083 ± 0.028 on V (B⁺ / D falling by about 3 % and 8 % instead of 11 % and
20 %). It assumes the joint model could use each domain's own prior, which it cannot without a domain label; X was
measured with the pooled prior in place, and the mixing cost under another centre is not identified; it inherits the
single-seed variation of the four networks involved per domain (B⁺_M, B⁺_spec, D_M, D_control).

The consequence pre-registered for "mostly the centre" (spec §8.4) applies whether the verdict is read as "centre"
or as "both" (§8.4 names no consequence for "both"; this extension is ours): "widening the data favours diffusion" is not
supported, beyond this regressor, until a joint regressor with a better centre has been tried.

### 9.5 Checks

Run as four independent, read-only checks (separate code, no GPU) on 2026-12-19.

- Every number, SE, interval, verdict and prediction flag of the report was recomputed from the 30 records: equal
  (largest relative difference 3e-15; the bootstrap reproduced to 1e-16, and its lower ends stay above 0.5 for 500
  other seeds, F 0.5002-0.5074, V 0.5001-0.5042).
- Integrity: L of each control record equals L of the joint record cube by cube (largest difference 0); the three
  records of a cell share sigma, R and the noise seed scheme; the control files equal the test lists in order.
- Provenance: the controls' arguments differ from D_V / D_M only in prior, sensor config, file list, save directory and
  device; the evaluated epochs are the lowest-monitoring-loss epochs; checkpoint sha256 match the records; the training
  code is identical between the D_V / D_M export (27a0e15) and the control export (18ae9bf).
- No leakage: no F test cube or test source image is in a training split; the V test runs share no run with training or
  monitoring (3 of 12 test runs share a scene code with training runs, as the run-wise split allows).
- D_F, trained and evaluated at an older commit on another machine: L recomputed on this machine for all 50 F test cubes
  at all five settings equals its records (largest difference 6.6e-7); D re-run on the CPU for 3 cubes per domain at
  60 and 20 dB for all six regressor-domain pairs (five networks, D_M on both domains; 36 values, D_F included) equals the records within 5.6e-4 (relative 1.5e-4).
- Not verified: the content of D_F's training data on the other machine (only the file names match); the run-to-run
  variance of this recipe.

### 9.6 Limits

One seed per network, so the ordering of the two parts is not established. D_F is not a paired twin of D_F|P (other
machine and commit, epoch 85 against 96); its training acts as an extra seed-like source on F only. T = C + X is one
path: the mixing cost under the specialists' centres or a mixture prior is not identified. The control does not
separate the linear centre from the scale map.

## 10. Addendum of 2026-12-19 (evening): two seeds and the mixture-prior regressor

Two later experiments bear on this note:
- the seed repeat (`2026-12-19-seed-repeat-RESULTS.md`): a seed-43 run of every regressor and a rerun of D_F's seed-42
  recipe on this machine;
- Phase 3e (`2026-12-19-mixture-prior-RESULTS.md`): a joint regressor D_X centred on a mixture of the two specialists'
  priors.

Both were pre-registered.

- **Q1 and Q2 on two seeds** (each regressor averaged over its two seeds; B⁺ one seed).
  - Q1 is "no"; Q2 is "diffusion gains", F −0.074 ± 0.014 and V −0.268 ± 0.036.
  - The cell Q1 F 30 dB moves from "no" to "undecided". By the seed-repeat spec §5, its seed-42 verdict stands as taken
    and is marked not robust to the regressor's seed.
- **Seed variation is large.**
  - A regressor's seed-43 run differs from its seed-42 run by 1.4–14 % on the same cubes (SNR-averaged; up to 27 % in a
    single setting). The seed SD of a network's mean log RMSE is 0.063 on F and 0.032 on V.
  - D_F's seed-42 run is the best of three runs of its recipe: the same seed rerun on this machine is 4.9 % worse, and
    seed 43 is another 8.8 % worse.
- **By the seed repeat's yardstick** (differences within 2 seed SDs are not read as design effects; applied post hoc):
  - **HSI-Drive, beyond seed variation:** the joint regressor's loss (T 1.348 on two seeds, 9 SDs) and the move towards
    diffusion (Q2 V, z 5.0–5.5 with seed and cube variation combined).
  - **Flowers:**
    - Q2 F is within it (z 1.2–1.5). With D_F's seed-43 run and D_M's seed-42 run (post hoc), Q2 F reads +0.013 ± 0.014.
    - T 1.102 is on the border (1.6–2.0 SDs, depending on σ).
    - The Q1 cell at 40 dB ("no") is beyond it under every choice of σ (2.5–2.9).
  - So §1 items 1 and 3 hold for HSI-Drive. On the flowers, item 1 holds at 40 dB and is borderline elsewhere. Item 3
    points the same way at both seeds but is not established.
- **§9 on two seeds.** "Which part is larger is not established" stands (not settled on either domain; seed-averaged
  share F 0.74, V 0.63). The pre-registered reading for that outcome is "both, about half each". Post hoc, from the eight
  choices of one seed per network:
  - On V both parts are clearly positive in every choice of one seed per network.
  - On F, two seeds determine neither the split nor the signs of C and X.
- **Statements of §9 that do not survive two seeds:**
  - §9.1 "both parts large and clearly positive": not on F.
  - §9.2, V 60 dB: the control's gain does not repeat (post hoc, seed 43: C +0.007 ± 0.014). The other prediction of the
    scale-map mechanism offered for it, C growing as the SNR falls on V, still holds.
  - §9.2 "the irregularity is the specialist's": the large flower C at 40 dB repeats at both seeds (C(40) much larger
    than C(30)), so it is not a property of one run. A weak post hoc hint of the cause:
    - against B⁺_F, from 60 to 40 dB, the networks with the flower prior move by −0.05 to +0.04, while the pooled-prior
      networks rise by +0.05 to +0.14;
    - L_pooled / L_R1 peaks at 40 dB (1.37).
  - §9.4 "the mixing part alone is larger than the diffusion prior's joint loss": on F they are now about equal
    (2.6 % against 2.3 %); on V it holds (11.6 % against 3.1 %). The post hoc "Q2 if only X" on F becomes −0.002 ± 0.012.
- **§9.4's open question, tested by Phase 3e.** A joint regressor with the specialists' priors as a mixture, which in
  effect knows each test cube's dataset, still loses to the specialists (QX1 "no"). Its comparison with the joint
  diffusion prior still moves towards diffusion (QX2 "diffusion gains" on both datasets, at seed 42 and on two seeds),
  but beyond seed variation on HSI-Drive only.
  - On HSI-Drive the better centre recovers part of D_M's loss: 62 % at seed 42 (pre-registered), about half on two
    seeds (post hoc).
  - On the flowers it recovers none.


## Addendum of 2026-12-20: six seeds on the flowers

`2026-12-19-flower-seeds-RESULTS.md` trained four more seeds (44–47) of every regressor scored on the flowers. Spec
b295074, k = 6 by ruling 2.

- **Item 1, flower part.** The flower part of item 1 ("4–25 % higher on the flowers") does not stand. SNR-averaged, D_M / D_F is 1.010 [0.896, 1.139].
  - Every flower cell of Q1 is "undecided", including 40 dB.
  - At 60 dB, D_M is about 5 % worse in all six seeds: 1.049 [1.017, 1.081]. That is within the 5 % tolerance.
- **Item 3, flower part.** The flower part of item 3 (Q2, B⁺ / D falls by 11 %) reads "no detectable change": +0.013 [−0.107, +0.133].
- **This note's earlier addendum.** Its flower statements are superseded: "holds at 40 dB" and "points the same way at both seeds".
- **What still stands.** Q1's two-dataset answer "no", carried by HSI-Drive, and every HSI-Drive statement.
- **Item 4.** B⁺_M is still better than D_M from 40 dB down on the flowers, at six D_M seeds.
- **Why.** The seed-42 D_F run used throughout this note is the best of seven runs of its recipe.
