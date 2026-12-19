# Phase 3e: one regressor for two datasets, centred on a mixture prior

Written and committed before the network of this phase was trained and before any result of it on a test cube existed. The numbers in
§3 were measured on calibration cubes only, before this text was written; nothing in the design was changed after them.

## 1. Question

Phase 3d (spec 2026-12-17 two-dataset) found that one regressor trained on flowers and HSI-Drive (D_M) is 4-46 % worse than the
specialists, while the diffusion prior trained on both (B+_M) barely changes; so B+ overtakes the regressor one SNR step earlier (Q2:
"diffusion gains" on both domains). The centre control (same spec, §8) showed that about half of D_M's loss comes from its pooled Gaussian
prior (the centre and the scale map), the other half from the mixing. The user asked on 2026-12-19 for the next step named in the handoff
(§12.4, item 2): a joint regressor whose centre comes from a better prior. The question is the user's from Phase 3d, asked of a better
designed regressor: **when the data widen to two datasets, does the guided prior still gain on the regressor?**

## 2. The mixture prior

A cube comes from one of two components k, drawn once per cube with probability pi_k; given k its pixels are independent,
x_p ~ N(mu_k, C_k), as under the single Gaussian prior every earlier regressor used. Given the cube's readings Y:

    w_k(Y)       = pi_k prod_p p_k(y_p) / sum_j pi_j prod_p p_j(y_p)
                   sequential: p_k(y_p) = N(y_p; R^T mu_k, R^T C_k R + sigma^2 I)
                   snapshot:   p_k(y_p) = N(y_p,c; r_c^T mu_k, r_c^T C_k r_c + sigma^2), c the channel pixel p measures
    centre       = sum_k w_k xhat_k                                    xhat_k: component k's linear MMSE estimate
    scale^2      = sum_k w_k (s_k^2 + (xhat_k - centre)^2)             s_k: component k's posterior std, per band

Both are exact on the 64-band grid. The scale map is floored at 0.02 (trainer scale) as before. The regressor's input and target are those
of every `regress_fam` model: the centre and the scale map in, (x - centre) / scale out.

- **Components:** the two specialists' own priors, unchanged: flowers `linear_prior_R1.npz` (sha256 1ad9108f...) and HSI-Drive
  `linear_prior_drive.npz` (sha256 ca6361c9...). Weights pi = 1/2, 1/2: the joint training draws 9,000 cubes of each domain per epoch.
  When a cube's weight on its own component is 1 (to float64 precision), its centre and scale map are exactly its specialist's.
- **Files:** `linear_prior_mix_flower_drive.npz` and `sensor/config_flower_drive_mix.json`, written once by
  `scripts/sensor/make_mixture_prior.py`. The config is the pooled config `config_flower_drive.json` with only the prior replaced, so the
  sensor, noise levels and training family are those of D_M. Code: `data_loader/mixture_mmse.py`.
- **Why a mixture over cubes and not over pixels.** Each cube comes from one dataset. A mixture over pixels (each pixel its own
  component) is a different and worse model of these data, and it never reduces to the specialist's centre. It is not trained here.
- **What the prior knows.** The components are fitted per dataset, so this prior uses the dataset membership of the training cubes,
  which neither D_M nor B_M was given (Phase 3d gave no model a domain label). At test time it uses only the readings, but in the
  evaluated settings the weights route almost every cube to its own component (§3): D_X in effect receives the dataset identity,
  inferred by a Bayes classifier built from per-dataset priors, and its scale map (an input of the network; constant over the image in
  sequential mode and different between the components) carries it as well. B+_M receives nothing equivalent. This favours the
  regressor and is a departure from Phase 3d.
- **Files as built.** The prior file and config were written by `make_mixture_prior.py` at commit 39460a6 (rebuilt after the code
  commit; the npz is byte-identical to the one first built from the working tree): `linear_prior_mix_flower_drive.npz` sha256
  addd968e3f8c..., config training sha 28a2e4599f78... (the pooled config's is f2e484113167...).

## 3. Check on calibration cubes, before this text

On the 68 flower and 68 HSI-Drive calibration cubes, with the evaluation's noise (script and output in `docs/analysis/phase3e_calib/`):

| Setting | wrong weight, F | wrong weight, V | L mix / L specialist, F | V | L pooled / L specialist, F | V |
|---|---|---|---|---|---|---|
| device 1, 60 dB | 0 / 68 | 0 / 68 | 1.000 | 1.000 | 1.157 | 1.130 |
| device 1, 40 dB | 0 | 0 | 1.000 | 1.000 | 1.417 | 1.565 |
| device 1, 30 dB | 0 | 0 | 1.000 | 1.000 | 1.334 | 1.701 |
| device 1, 20 dB | 6 | 0 | 1.043 | 1.000 | 1.160 | 1.811 |
| device 2, 30 dB | 1 | 0 | 1.004 | 1.000 | 1.141 | 1.832 |
| snapshot, 20 dB (training only) | 13 | 28 | 1.023 | 1.348 | 1.162 | 1.283 |
| snapshot, 50 dB (training only) | 17 | 25 | 1.020 | 1.415 | 1.177 | 1.411 |

("wrong weight": the cube's weight on the other domain's component is above 1/2. Ratios are geometric means of the per-cube ratios.)

- In the evaluated settings (sequential readings) the weights are 0 or 1 to within 1e-6 and right, except for 6 flower cubes at 20 dB
  and 1 on device 2: the mixture's centre is the specialist's on almost every test cube.
- In snapshot mode, half of the training family, the weights are often wrong and still 0 or 1: with one channel per pixel the
  pixel-independent Gaussian is overconfident. The mixture's centre is then worse than the pooled one on HSI-Drive. The weights are
  not tempered or tuned for this; the prior is the plain one of §2. This is a known weakness of this design, in training only.
- Own weights between 1e-6 and 1 - 1e-6 occurred in 5 of the 952 cube-settings, all in snapshot mode. Weights not exactly 0 or 1 in
  float64 occurred in 50 (one sequential: a wrongly weighted flower cube at 20 dB, own weight about 5e-138); such weights change the maps
  by nothing measurable.

## 4. The network

| Name | Trained on | Prior (centre and scale map) |
|---|---|---|
| D_X | F + V, `lists_flower_drive.json` (9,000 + 9,000 per epoch; monitoring 800 + 800) | the mixture prior of §2 |

Everything else as D_M: `regress_fam`, 64 base channels, L1 loss, batch 8, learning rate 1e-4 (final factor 0.033), gradient clip 1,
seed 42, 100 epochs, validation and a checkpoint every epoch (all kept), one GPU, the checkpoint with the lowest monitoring loss. Precisely:
D_X's `args.json` must equal D_M's (`runs/regress_fam_l1_flowerdrive_b64/args.json`) in every argument except prior, sensor_config,
save_dir and device; the evaluation queue checks this (`scripts/sensor/check_run_args.py`) before it writes any record. Run
`runs/regress_fam_l1_flowerdrive_mixprior_b64`, started with `scripts/pilot/launch_run.sh` from a frozen export of the commit that holds
this spec. The training code differs from D_M's only by the dataset's mixture branch. No prior network is trained.

## 5. Evaluation

The 50 F test cubes and 50 V test patches of Phase 3d, the same five settings (device 1 sequential at 60, 40, 30 and 20 dB; device 2
sequential at 30 dB) and the same noise. Records `p3e_X_on_{F,V}_{setting}_main` (methods L and D), each with every cube's component
weights. The records of the specialists (D, B+), of D_M and of B+_M are those of Phase 3d; no diffusion model is run again.

Integrity check: on every cube whose weight on its own component is 1, L in D_X's record must equal L in the specialist's record (within
1e-4 % of the range). If it fails, no QX verdict is taken until the cause is found and recorded as a ruling; a re-evaluation uses new
record names.

Let rho(a, b) be the per-cube log(RMSE_a / RMSE_b) and r(a, b) its mean over cubes, with the clustered SE (F: source image, V: run).

- **QX1, does the mixture-centred regressor serve both?** The rule of Phase 3d's Q1 with D_X in place of D_M: per domain and device-1
  SNR, yes if r(D_X, D_specialist) + 2 SE <= log 1.05, no if r - 2 SE > log 1.05, otherwise undecided. "Yes" only if all 8 cells are yes,
  "no" if any is no.
- **QX2, does widening the data still favour diffusion? (the main question)** The rule of Phase 3d's Q2 with D_X: per domain, with each
  cube's value averaged over the four device-1 SNRs, delta = rho(B+_M, D_X) - rho(B+_specialist, D_specialist). Diffusion gains if
  delta + 2 SE < 0, regression gains if delta - 2 SE > 0, otherwise no detectable change.
  Note: delta = rho(B+_M, B+_specialist) - rho(D_X, D_specialist), and the first term is known from Phase 3d: +0.023 +- 0.011 on F and
  +0.031 +- 0.027 on V (SNR-averaged per cube). A classifier that only routed each cube to the existing specialists (D_X = D_specialist)
  would therefore already give "regression gains" on F and "no detectable change" on V. For a uniform per-cube effect, "no detectable
  change" corresponds to D_X / D_specialist in about (1.001, 1.046) on F and (0.977, 1.089) on V.
- **QX3, which is better as the single model?** Per domain and setting, r(B+_M, D_X) at 2 SE: diffusion, regression or tie; reported
  next to Phase 3d's r(B+_M, D_M) and the specialists' r(B+, D).

Reported, not judged: r(D_X, D_M); r(L_X, L_specialist); r(B+_specialist, D_X), the specialist diffusion prior (which, like D_X, in
effect knows the dataset) against D_X; per setting the number of cubes with a wrong weight (own weight below 1/2), with a soft weight (own
weight in (1e-6, 1 - 1e-6)) and not exactly 0 or 1, and the wrongly weighted cubes' mean rho(D_X, D_specialist); the share of D_M's loss
that remains, mean rho(D_X, D_spec) / mean rho(D_M, D_spec) over the four device-1 SNRs, with a 95 % cluster-bootstrap interval (10,000
resamples, seed 0). A diagnostic on the monitoring cubes (not test cubes), also reported only: with the trainer's validation draws, the
per-item RMSE of D_X, D_M and the domain's specialist, grouped by domain, measurement mode and right or wrong weight, to show how much the
snapshot items with a wrong weight cost in training. The report `sensor/report__p3e_mixture_prior.json` is written once
(`scripts/sensor/compare_mixture_prior.py`; queue `scripts/sensor/queue_mixture_prior.py`).

## 6. Predictions

My confidence is low: my predictions on this question failed three times (3d predictions 1 and 2, the control's prediction 1).

1. D_X / D_specialist, geometric mean over the four device-1 SNRs: at most 1.05 on F and at most 1.08 on V (D_M: 1.152 and 1.283).
   Reason: with its specialist's centre and scale map, what is left is the mixing, which the control put at 1.06 (F) and 1.12 (V) on the
   pooled centre; here the domain can also be read from the scale map, so I expect less.
2. QX1: undecided overall: no cell "no", and not every cell "yes" (the "yes" rule needs the ratio within about 1.02 on F). Holds if
   QX1's answer is "undecided".
3. QX2: no detectable change on either domain (Phase 3d with D_M: diffusion gains on both, delta -0.119 on F and -0.218 on V). Holds if
   both verdicts are "no detectable change".
4. QX3 on device 1, per cell: F 60 dB tie or regression, F 40 dB tie or regression, F 30 dB diffusion, F 20 dB diffusion; V 60, 40 and
   30 dB tie or regression, V 20 dB diffusion. (B+_M beat D_M at F 40 dB and V 30 dB.) Holds if all 8 cells are as listed. Device 2 is
   not predicted.

Predictions 1-4 are graded in the report (`predictions`).

What the outcomes would mean. QX2 compares a regressor that in effect knows the dataset (§2) with a joint diffusion prior that does not.
No detectable change (or regression gains): a joint regressor given per-dataset Gaussian priors keeps its place against the label-free
joint diffusion prior; Phase 3d's "widening the data favours diffusion" then holds only for a regressor without such a prior, not for
regression as such. It does not show that widening costs nothing: a pure router to the specialists would score as well. Diffusion
gains: even with per-dataset priors, one regressor for both datasets falls behind; the cost is that of shared weights together with
training on snapshot items whose weight is wrong (§3), which this design does not separate (the monitoring diagnostic of §5 gives a
hint).

## 7. Limits known in advance

One seed. A second seed of D_X and of the five Phase 3d regressors is pre-registered separately (spec 2026-12-19 seed-repeat, committed
before any D_X test record); QX1-QX3 are taken once here, at seed 42, and the seed repeat reports them on two seeds without replacing
them. The prior uses the training cubes' dataset membership, and in the evaluated settings D_X in effect knows each test cube's dataset,
which B+_M does not (§2); with many or unlabelled datasets the prior would have to be fitted another way. Two datasets. Snapshot-mode
weights are poor (§3), in training only, so a loss of D_X mixes the cost of shared weights with that of mis-weighted training items.
D_F was trained at an earlier commit on another machine; D_V, D_M and D_X on this code and machine. The B+ records are Phase 3d's.

## 8. Rulings

None yet.
