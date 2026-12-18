# Phase 3d: one model for two datasets — does regression still serve both, or does the guided prior gain?

Written and committed before any model of this phase was trained and before any result on a test cube existed.

## 1. Question

The user's question: can one regressor serve the flower dataset and HSI-Drive together, or does diffusion become the better
choice once the data distribution is wider (several datasets)?

Expectation from theory: the regressor's target is the conditional mean, and for RMSE the conditional mean under the mixed
distribution is optimal, so widening the data does not by itself favour a sampler. What can differ is how much each *trained*
network loses when it has to cover two domains. That is what this phase measures.

## 2. Data

| Domain | Cubes | Split |
|---|---|---|
| F, flowers (HFD100) | as in Phase 3: 9,000 training patches, 800 monitoring patches, 50 test cubes (`ddpm1000_subset`), 68 calibration cubes | unchanged |
| V, HSI-Drive v1.1 | 276 driving images, 216 x 409, 25 bands, `cubes_float32`; cut into 64 x 64 patches | by recording run (below) |

- **Runs.** Images with the same scene code and consecutive numbers are one recording run (57 runs). Runs, not images, are split:
  12 test, 9 monitoring / calibration, 36 training (seeded permutation, seed 0). Statistics on V are clustered by run.
- **Patches.** Training and monitoring: a 7 x 14 grid of positions per image, test and calibration from the same grid. Patches with
  more than 1 % of their elements at the camera's ceiling (4095) are dropped, because their "truth" is clipped. Then, seeded:
  9,000 training, 800 monitoring, 68 calibration (monitoring runs, disjoint from the 800), 50 test patches (cycling over the runs and their images).
- **Normalisation** is the flower loader's: each patch min-max to [0, 1].
- **Bands.** The 25 bands are placed on the project's 31-band axis **by index** (linear interpolation from 25 to 31 points), as the
  user's earlier HSI repository assigned HSI-Drive bands to sensor rows by index. The camera's real range (535-975 nm in the
  HSI-Drive 2.0 paper) is not the axis the sensor matrix is read on. So V is a second *distribution of spectra* seen by the same simulated
  sensor, not a claim about recovering real driving spectra.
- The sensor (device 1, 30 states), the noise level for a given SNR (the Phase 3 `P_y`, hence the same sigma) and the training
  family (20-50 dB plus a 60 dB floor, half sequential, half snapshot) are those of Phase 3 for both domains.

## 3. Models

| Name | Trained on | Linear prior | Status |
|---|---|---|---|
| D_F, B_F | F | `linear_prior_R1.npz` | exist (epoch 85 by monitoring loss; epoch 100) |
| D_V, B_V | V | fitted on V's training patches | new |
| D_M, B_M | F + V (18,000 patches per epoch) | fitted on equally many pixels of both | new |

- Same networks, losses, batch size, learning rate, seed (42) and 100 epochs as D_F and B_F. An M epoch is twice as long, so every
  domain is seen as often as by its specialist. No domain label is given to any model.
- D: checkpoint with the lowest monitoring loss (M: over both domains' 800 patches). B: epoch 100, x0-prediction, as B_F.
- B+ (the method compared) is B with the Phase 3b posterior draw. Its kernel is fitted per prior on that prior's calibration
  cubes (V: 68, M: 68 + 68 pooled, F: the existing file) at 20 dB, K = 8, 50 steps. K = 32 draws, 50 guidance steps in the evaluation.

## 4. Evaluation

50 F test cubes and 50 V test patches; device 1 sequential at 60, 40, 30 and 20 dB, and device 2 sequential at 30 dB (never trained on).
Metric: RMSE in % of the [0, 1] range of each method's point estimate (B+: mean of the draws). CRPS and 90 % coverage of B+ are
reported, not judged. Also reported: L (the linear MMSE with each prior) and the specialists on the *other* domain (D_F and B+_F on V).

Let r(a, b) be the mean over cubes of log(RMSE_a / RMSE_b), with its clustered SE (F: source image, V: run).

- **Q1, does one regressor serve both?** For each domain and each device-1 SNR: yes if r(D_M, D_specialist) + 2 SE <= log 1.05;
  no if r - 2 SE > log 1.05; otherwise undecided. The answer is "yes" only if all 8 cells are yes, "no" if any cell is no.
- **Q2, does widening favour diffusion?** Per domain, with the per-cube value averaged over the four device-1 SNRs:
  delta = r(B+_M, D_M) - r(B+_specialist, D_specialist). Diffusion gains if delta + 2 SE < 0, regression gains if delta - 2 SE > 0,
  otherwise no detectable change.
- **Q3, which is better as the single model for both?** Per domain and setting, r(B+_M, D_M) at 2 SE: diffusion, regression or tie.

## 5. Predictions

1. Q1: yes on F (D_M / D_F between 1.00 and 1.05) and yes on V (0.95 to 1.05).
2. Q2: no change larger than 5 % on either domain.
3. Q3 on F repeats Phase 3: D and B+ within 5 % of each other at 60 and 40 dB, B+ better at 30 and 20 dB on device 1 and clearly better on device 2.
4. Q3 on V: the same order as on F.
5. Specialists on the unseen domain (F models on V) are at least 1.5 times worse than the V specialists at 30 and 20 dB, B+ as well as D:
   a wrong prior hurts both, unlike a changed sensor, which hurts only D.

## 6. Limits known in advance

One seed per network. V has few independent runs (36 for training, 12 for testing). V's "truth" contains the camera's own noise. Band
placement is by index. Two datasets are a small widening; the result does not extend by itself to many datasets.

## 7. Rulings

1. (before training) While checking the built domain I computed the linear MMSE of the three priors on 40 V calibration patches and on 40
   flower cubes that I took to be outside the test set. Two of those 40 flower cubes are test cubes and 11 are gate cubes. Only the linear
   baseline was computed on them, nothing was chosen from it, and the design above did not change.
2. (before training) The 50 V test patches come from 47 different images: some images had no unclipped patch left to pick, so the
   cycling returned to others.

## 8. Addendum of 2026-12-18, after the results of §4: the centre control

Written after `sensor/report__p3d_two_domains.json` existed and before either network of this addendum was trained. The user asked for
this control on 2026-12-18.

### 8.1 Why

Q1's answer was no: the regressor trained on both domains is 4-46 % worse than the specialists, the diffusion prior trained on both is
not. The results note leaves the cause open. The regressor's input is the linear MMSE estimate under one Gaussian prior and its target is
the residual from it, scaled by that prior's posterior std. The pooled prior's estimate is itself 15-38 % (F) and 20-65 % (V) worse than
the specialists'. So the loss may come (a) from the pooled centre and scale, a choice of parametrisation, or (b) from one network having
to cover two domains.

### 8.2 The two control networks

| Name | Trained on | Prior (centre and scale map) |
|---|---|---|
| D_F\|P | F only: the Phase 3 loader's 9,000 training files, its 800 monitoring files | the pooled prior, `linear_prior_flower_drive.npz` with `config_flower_drive.json` |
| D_V\|P | V only: `lists_drive.json` | the pooled prior |

Everything else as D_V and D_M: network, L1 loss, optimiser, batch size, seed 42, 100 epochs, the code (the training files are unchanged
since 27a0e15), the checkpoint with the lowest monitoring loss. No prior network is trained and B+ is not part of the control.

### 8.3 Evaluation

The 50 F test cubes and 50 V test patches of §4, the same five settings and the same noise. Records `p3d_PF_on_F_*_main` and
`p3d_PV_on_V_*_main` (methods L and D). Integrity check: L in a control record must equal L in the joint model's record on that domain,
cube by cube (same prior, same noise).

Per cube, with rho(a, b) = log(RMSE_a / RMSE_b):

- the total loss T = rho(D_M, D_specialist), known from §4;
- the centre part C = rho(D_control, D_specialist): what the pooled centre costs when the data stay those of one domain;
- the mixing part X = rho(D_M, D_control): what the second domain costs when the centre is already the pooled one. T = C + X.

Per domain, each cube's C and T are averaged over the four device-1 SNRs. share = mean C / mean T, with a 95 % percentile interval from
a cluster bootstrap (clusters as in §4, 10,000 resamples, seed 0).

- **Mostly the centre:** the interval's lower end is above 0.5.
- **Mostly the mixing:** the interval's upper end is below 0.5.
- **Both:** otherwise.

C and X per SNR and for device 2 at 30 dB are reported with clustered SEs, not judged. The report is written once
(`sensor/report__p3d_centre_control.json`).

### 8.4 Predictions

1. Mostly the mixing on both domains (share below 0.5), with D_control / D_specialist at most 1.10 on F and 1.15 on V at every device-1
   SNR. Reason: the pooled centre is a linear function of the same readings as the specialist's centre and keeps at least as much of
   them (its prior is wider), so a network that sees one domain only can learn that domain's prior on top of it. The joint network has to
   tell the domains apart from a noisy input as well.
2. On both domains C is largest at 20 dB, where the prior matters most.

My confidence is low: predictions 1 and 2 of §5, on this same question, both failed.

What each outcome would mean. Mostly the centre: the Phase 3d result is about this regressor's parametrisation, and "widening the data
favours diffusion" is not supported until a joint regressor with a better centre (a mixture prior, or none) has been tried. Mostly the
mixing: the result stands as a property of the trained regressor at this size and seed.

### 8.5 Limits

One seed per network. The run-to-run variation of this recipe was not measured in Phase 3; the only repeat on record is the B-track's
(1.962 against 1.952 % at seeds 42 and 43). D_F was trained at an earlier commit on another machine; D_V, D_M and both controls on the
same code and machine. The control separates centre from mixing. It does not say which centre would work better.
