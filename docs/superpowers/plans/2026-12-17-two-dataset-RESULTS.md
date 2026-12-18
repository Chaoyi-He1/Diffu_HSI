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
   11 % on F and 20 % on V). The whole movement is the regressor getting worse, not the prior getting better.
4. **As the single model for both** (Q3): B⁺ is better from 40 dB down on the flowers and from 30 dB down on HSI-Drive,
   and on device 2; at 60 dB the regressor ties on the flowers and is 18 % better on HSI-Drive.
5. **Why the joint regressor loses was not separated** (§5): its starting point, the linear estimate under one pooled
   Gaussian prior, is itself 15–65 % worse than under the specialists' priors.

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
is about the optimum; the trained joint regressor is 4–46 % from its specialists.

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
- **A control that would separate them** (not run, not pre-registered): specialists trained on one domain but centred
  on the pooled prior. If they lose as much as the joint regressor, the centre is the cause; if they match the
  specialists, the mixing is.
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
