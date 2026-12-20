# Phase 3e — one regressor for both datasets, centred on a mixture prior: Results

Spec and pre-registration: `docs/superpowers/specs/2026-12-19-mixture-prior-regressor-design.md` (committed as 948c9cd
before D_X was trained; the seed-repeat spec 3376cf7 before any D_X test record). Results of 2026-12-19: report
`sensor/report__p3e_mixture_prior.json` and monitoring diagnostic `sensor/diag__p3e_monitoring.json` (each written once
by the queue). The seed repeat, whose report came the same afternoon (`2026-12-19-seed-repeat-RESULTS.md`), recomputes
QX1 and QX2 on two seeds; §3 gives both, and the seed-42 verdicts stand as taken.

Conventions as in Phase 3d (`2026-12-17-two-dataset-RESULTS.md`): RMSE in % of the [0, 1] range; 50 flower test cubes
(F, 45 source images) and 50 HSI-Drive test patches (V, 12 recording runs); a ratio is exp(mean over cubes of the log
ratio), "± SE" its clustered SE on the log scale (F by source image, V by run), a decision at 2 SE. Device 1, sequential
mode, unless device 2 is named.

**D_X** is the new regressor. It is trained like D_M on flowers + HSI-Drive (9,000 + 9,000 patches per epoch, no domain
label). Its linear centre and scale map come from a mixture of the two specialists' Gaussian priors, with weights per cube
computed from the readings (spec §2). In the evaluated test settings the weights put the whole mass on the cube's own
dataset on 497 of 500 cube-settings, so on the test cubes D_X starts from exactly the specialist's centre and scale map.
The exceptions are 3 flower cubes at 20 dB. **D_spec** is the domain's specialist (D_F or D_V). **D_M** is Phase 3d's
joint regressor with the single pooled Gaussian prior. **B⁺** is the diffusion prior with the posterior draw (Phase 3d's
records, not re-run, one seed).

## 1. Result

1. **One regressor for both datasets still does not serve them as well as the specialists**, even with per-dataset
   priors (QX1: no, at seed 42 and on two seeds). At seed 42, D_X is 6–36 % worse than the flower specialist and 5–15 %
   worse than the HSI-Drive specialist at the four device-1 SNRs. Averaged over the SNRs, it is 1.197 on F and 1.099 on V
   at seed 42, and 1.129 and 1.158 on two seeds.
2. **Widening the data still favours diffusion** (QX2, the main question: diffusion gains on both datasets, at seed 42
   and on two seeds).
   - Delta at seed 42: −0.157 ± 0.015 on F, −0.064 ± 0.027 on V. On two seeds: −0.098 ± 0.014 and −0.116 ± 0.031.
   - Read as the spec (§6) pre-registered: even with per-dataset Gaussian priors, which in effect tell it the dataset, one
     regressor for both datasets falls further behind its specialists than the joint diffusion prior does.
   - So Phase 3d's "widening favours diffusion" does not hinge on the pooled Gaussian centre, which the centre control had
     left open (Phase 3d note §9.4).
3. **The answer is established on HSI-Drive only** (seed-repeat note, §1 item 5 and §4). The seed repeat's yardstick
   (differences within about 2 seed SDs are not read as design effects), applied post hoc to the two-seed values:
   - **HSI-Drive, beyond seed variation:** D_X / D_V 1.158 (4.6 SDs) and QX2 V −0.116 (z 2.3–2.6 with seed and cube
     variation combined).
   - **Flowers:**
     - QX2 F −0.098 stays below 2 SDs under every choice of σ (z 1.5–1.95). With D_F's seed-43 run and D_X's seed-42 run,
       QX2 F reads "no detectable change" (−0.025 ± 0.014).
     - D_X / D_F 1.129 is on the border: 1.9 SDs with the pre-registered σ_F, 2.5 without D_F's machine part.
   - Part of the seed-42 "D_X is 20 % worse than D_F" reflects that run of D_F, the best of three runs of its recipe.
     Seed-42 D_X is 5 % worse than D_F's seed-43 run, 14 % worse than its same-seed rerun and 12 % worse than the two-seed
     D_F.
4. **The better centre helps on HSI-Drive and not on the flowers.**
   - **HSI-Drive:**
     - D_X is 14 % better than D_M (device-1 geometric mean 0.857 at seed 42; 0.861 at seed 43, post hoc).
     - Share of D_M's loss against the specialist that remains: 0.38 [0.26, 0.48] at seed 42 (pre-registered, 62 %
       recovered); 0.49 on two seeds (post hoc; 0.35–0.61 across seed choices). About half to two thirds is recovered.
     - On device 2, a sensor no network was trained on, D_X / D_V is 1.06 against D_M's 1.70 at seed 42 (1.10 and 1.80 on
       two seeds).
   - **Flowers:**
     - D_X is no better than D_M at either seed (1.039 at seed 42, 1.009 at seed 43, post hoc), although its centre error
       is 11–27 % lower. This comparison does not involve D_F.
     - The flower remaining share, 1.27 [1.14, 1.45] at seed 42, cannot be estimated with two seeds (post hoc: 0.90 to
       6.2 across seed choices).
5. **As the single model** (QX3, seed 42; not repeated): B⁺_M is better from 40 dB down on the flowers and at 20 dB on
   HSI-Drive. D_X is better at 60 and 40 dB on HSI-Drive. F 60 dB and V 30 dB are ties.
6. **All four predictions failed** (§4); this is the fourth time my predictions on this question failed.

## 2. The numbers (seed 42)

| test domain | setting | D_spec / D_M / D_X | L_spec = L_X / L_M | D_X / D_spec (QX1) | D_X / D_M | B⁺_M / D_X (QX3) | B⁺_M / D_M (3d) |
|---|---|---|---|---|---|---|---|
| F | 60 dB | 1.055 / 1.095 / 1.123 | 1.074 / 1.282 | 1.063 (+0.061 ± 0.012) undecided | 1.022 (+0.021 ± 0.019) | 1.009 tie | 1.031 tie |
| F | 40 dB | 1.815 / 2.148 / 2.087 | 2.604 / 3.596 | 1.162 (+0.150 ± 0.015) **no** | 0.968 (−0.032 ± 0.012) | 0.878 diffusion | 0.850 diffusion |
| F | 30 dB | 2.435 / 2.741 / 2.963 | 4.109 / 5.216 | 1.220 (+0.199 ± 0.012) **no** | 1.078 (+0.075 ± 0.012) | 0.720 diffusion | 0.777 diffusion |
| F | 20 dB | 3.080 / 3.804 / 4.229 | 6.314 (L_X 6.510) / 7.269 | 1.360 (+0.307 ± 0.026) **no** | 1.092 (+0.088 ± 0.025) | 0.704 diffusion | 0.769 diffusion |
| F | device 2, 30 dB | 3.992 / 4.621 / 4.334 | 5.000 / 5.657 | 1.092 (+0.088 ± 0.016) reported only | 0.944 (−0.058 ± 0.014) | 0.536 diffusion | 0.505 diffusion |
| V | 60 dB | 1.067 / 1.112 / 1.108 | 1.279 / 1.537 | 1.052 (+0.051 ± 0.013) undecided | 0.982 (−0.018 ± 0.017) | 1.206 **regression** | 1.184 regression |
| V | 40 dB | 1.768 / 2.149 / 1.934 | 2.445 / 3.368 | 1.117 (+0.110 ± 0.027) **no** | 0.861 (−0.150 ± 0.026) | 1.104 **regression** | 0.950 tie |
| V | 30 dB | 2.085 / 2.616 / 2.212 | 3.089 / 4.640 | 1.078 (+0.075 ± 0.029) undecided | 0.810 (−0.211 ± 0.022) | 1.066 tie | 0.863 diffusion |
| V | 20 dB | 2.561 / 3.592 / 2.893 | 4.267 / 7.035 | 1.153 (+0.142 ± 0.025) **no** | 0.788 (−0.239 ± 0.016) | 0.805 diffusion | 0.634 diffusion |
| V | device 2, 30 dB | 2.464 / 3.974 / 2.596 | 3.327 / 5.431 | 1.060 (+0.058 ± 0.023) reported only | 0.622 (−0.475 ± 0.037) | 0.900 tie | 0.560 diffusion |

D and L are mean RMSE over the 50 cubes. Ratios are geometric means of per-cube ratios, with the log ratio ± clustered SE
in brackets. L_X equals L_spec cube by cube wherever the cube's own weight is 1 (largest difference 0), which is the
integrity check of spec §5.

**Three mis-weighted cubes.** At F 20 dB the weights sent three flower cubes, all of class P024, to the HSI-Drive
component; the calibration check had expected about 6 in 68. On them D_X is 2.35–2.59 times D_F's error (D_M:
1.22–1.37 times). Leaving them out (post hoc) gives F 20 dB QX1 1.308 (still "no"), QX2 F −0.149 ± 0.015 and an F share
of 1.25 [1.12, 1.45]. No conclusion changes.

**The seed-43 networks** (seed-repeat records; post hoc, not in either report): D_X / D_M per cell at matched seeds.

| | 60 dB | 40 dB | 30 dB | 20 dB | device 2 | device-1 geometric mean |
|---|---|---|---|---|---|---|
| F, seed 42 | 1.022 | 0.968 | 1.078 | 1.092 | 0.944 | 1.039 (+0.038 ± 0.008) |
| F, seed 43 | 1.018 | 0.932 | 1.031 | 1.060 | 0.926 | 1.009 (+0.009 ± 0.009) |
| V, seed 42 | 0.982 | 0.861 | 0.810 | 0.788 | 0.622 | 0.857 (−0.155 ± 0.016) |
| V, seed 43 | 1.034 | 0.869 | 0.785 | 0.780 | 0.606 | 0.861 (−0.149 ± 0.012) |

On F, D_X is worse at 30 and 20 dB and better at 40 dB and on device 2 at both seeds, and 60 dB is a tie at both. The
SNR-averaged difference is small and shrinks at seed 43, because D_M's seed-43 run is 4.4 % worse while D_X's is 1.4 %
worse. On V the gain repeats in size.

## 3. The pre-registered questions

**QX1, does the mixture-centred regressor serve both?** This is Phase 3d's Q1 rule with D_X: yes if log(D_X / D_spec) +
2 SE ≤ log 1.05 in all eight device-1 cells, no if any cell has log − 2 SE > log 1.05.

| | 60 dB | 40 dB | 30 dB | 20 dB | SNR-averaged |
|---|---|---|---|---|---|
| F, seed 42 | 1.063, undecided | 1.162, no | 1.220, no | 1.360, no | 1.197 (+0.179 ± 0.010) |
| V, seed 42 | 1.052, undecided* | 1.117, no | 1.078, undecided* | 1.153, no | 1.099 (+0.094 ± 0.021) |
| F, two seeds | 1.063, undecided | 1.116, no | 1.127, no | 1.214, no | 1.129 |
| V, two seeds | 1.091, no | 1.166, no | 1.127, no | 1.256, no | 1.158 |
| (3d, D_M / D_spec: F, seed 42) | 1.040 | 1.200 | 1.132 | 1.246 | 1.152 |
| (3d, D_M / D_spec: V, seed 42) | 1.071 | 1.298 | 1.331 | 1.464 | 1.283 |

\* not robust to the regressor's seed (seed-repeat spec §5).

**Answer: no**, at seed 42 and on two seeds. "Two seeds" averages each regressor's per-cube log RMSE over its seed-42
and seed-43 runs (seed-repeat spec, S3). On F the seed-43 specialist is much weaker, so the flower ratios shrink. On V the
seed-43 specialist is stronger (seed 43 / seed 42 = 0.926), so the HSI-Drive ratios grow. Two cell verdicts differ on two
seeds (V 60 dB and V 30 dB: undecided → no). By the seed-repeat spec §5, the seed-42 verdicts of these cells stand as taken
and are marked not robust to the regressor's seed. Post hoc: at seed 43 alone, all four flower cells are undecided, and
"no" is carried by HSI-Drive (V 20 dB is 5.6 seed SDs beyond the 5 % tolerance).

**QX2, does widening the data still favour diffusion? (the main question)** delta = log(B⁺_M / D_X) − log(B⁺_spec /
D_spec), per cube averaged over the four device-1 SNRs. By the identity of spec §5, delta = the prior's part
log(B⁺_M / B⁺_spec), known from Phase 3d and the same at both seeds, minus the regressor's part log(D_X / D_spec).

| | delta ± SE | ratio | verdict | regressor's part log(D_X / D_spec) | prior's part (3d) | 3d delta with D_M |
|---|---|---|---|---|---|---|
| F, seed 42 | −0.157 ± 0.015 | 0.855 | diffusion gains | +0.179 ± 0.010 | +0.023 ± 0.011 | −0.119 ± 0.017 |
| V, seed 42 | −0.064 ± 0.027 | 0.938 | diffusion gains | +0.094 ± 0.021 | +0.031 ± 0.027 | −0.218 ± 0.035 |
| F, two seeds | −0.098 ± 0.014 | 0.907 | diffusion gains | +0.121 | +0.023 ± 0.011 | −0.074 ± 0.014 |
| V, two seeds | −0.116 ± 0.031 | 0.890 | diffusion gains | +0.147 | +0.031 ± 0.027 | −0.268 ± 0.036 |

"No detectable change" would have needed D_X / D_spec within about (1.001, 1.046) on F and (0.977, 1.089) on V (spec §5).
A pure router to the existing specialists (D_X = D_spec) would have scored "regression gains" on F.

How firm each verdict is:
- The seed-42 V verdict was 2.3 SE from zero (12 runs). On two seeds it is 3.8 cube SE. With the regressors' seed variation
  added (post hoc), z is 2.3–2.6.
- On F, z is 1.5–1.95 with the seed variation added (post hoc), below 2.
- Only the regressors have two seeds; the B⁺ side of every delta is one seed.

**QX3, which is better as the single model?** B⁺_M against D_X at 2 SE (table of §2, seed 42). Compared with Phase 3d's
D_M, the verdict changes at V 40 dB (tie → regression), V 30 dB (diffusion → tie) and V device 2 (diffusion → tie). V 60
dB stays regression and V 20 dB stays diffusion. On F no cell changes.

Reported, not judged: B⁺_spec / D_X, the specialist diffusion prior against D_X (both in effect know the dataset). On F it
is 0.925 / 0.894 / 0.745 / 0.666 at 60/40/30/20 dB and 0.579 on device 2, so B⁺_F is better everywhere. On V it is
1.183 / 1.061 / 1.028 / 0.783 and 0.834 on device 2.

**The share of D_M's loss that remains** (reported, not judged): mean log(D_X / D_spec) / mean log(D_M / D_spec) over the
four device-1 SNRs. At seed 42 it is F 1.27 [1.14, 1.45] and V 0.38 [0.26, 0.48] (95 % cluster bootstrap). On two seeds,
post hoc and from the seed report's QX1 cells and S2's T, it is F 0.121 / 0.097 = 1.24 and V 0.147 / 0.299 = 0.49.
- On V the share is stable enough: 0.35–0.61 across the eight choices of one seed per network. D_X recovers about half
  of D_M's loss or more.
- On F the denominator is 1.6 seed SDs (2.0 without D_F's machine part): its seed SD is about two thirds of it. The share
  runs from 0.90 to 6.2 across seed choices (1.17 at matched seed 43, 1.20 with the rerun as specialist), so it is not
  determined.

## 4. The predictions (spec §6)

| | prediction | outcome |
|---|---|---|
| 1 | D_X / D_spec (geometric mean over the four device-1 SNRs) ≤ 1.05 on F and ≤ 1.08 on V | **failed**: 1.197 on F (worse than D_M's 1.152), 1.099 on V. On two seeds 1.129 and 1.158 |
| 2 | QX1 undecided (no cell "no", not every cell "yes") | **failed**: five of the eight device-1 cells are "no" (seven on two seeds) |
| 3 | QX2 no detectable change on both domains | **failed**: diffusion gains on both |
| 4 | QX3 per device-1 cell: F 60 tie/regression, F 40 tie/regression, F 30 and 20 diffusion; V 60, 40, 30 tie/regression, V 20 diffusion | **failed** at F 40 dB (diffusion, 0.878); the other seven cells held |

The reasoning behind prediction 1 (spec §6) was this. With the specialist's centre and scale map, only the mixing cost
should be left, which the centre control put at 1.06 (F) and 1.12 (V) under the pooled centre.
- At seed 42, D_X ends close to that on V (1.099) and far above it on F (1.197).
- On two seeds the pooled-centre mixing cost X is 1.026 (F) and 1.116 (V), and D_X / D_spec is 1.129 and 1.158. Both are
  above it: on V by about one seed SD, on F by 1.5–2 seed SDs.
- The bound itself was missed by far on F in every reading (1.197, 1.129) and on V on two seeds (1.158). At seed 42 on V
  it was missed narrowly: 1.099 against 1.08, with a 2 SE interval of [1.054, 1.146].

## 5. What is and is not shown

- **Shown on HSI-Drive, beyond seed variation:**
  - With this recipe, a joint regressor whose centre and scale map come from the per-dataset priors is clearly worse
    than the specialist.
  - The comparison with the joint diffusion prior still moves towards diffusion. This holds although D_X in effect knows
    each cube's dataset and B⁺_M does not, so the comparison is tilted towards the regressor.
  - The better centre helps a lot compared with the pooled one, at both seeds and most on device 2.
- **On the flowers, the same direction, at or within seed variation.**
  - D_X is worse than the specialist at both seeds by about two seed SDs (1.9–2.5, depending on σ).
  - Diffusion gains at both seeds by less than two (z 1.5–1.95).
- **Not shown: why the flowers gain nothing.** On the flower test cubes D_X has exactly D_F's inputs. Its centre's
  error is 11–27 % lower than D_M's, and yet its output is no better than D_M's. Three readings are open, and none was tested:
  - (a) **Shared weights.** One network for two datasets costs the flowers, whatever the centre.
  - (b) **Mis-weighted training items.** In snapshot mode, about 19 % of the flower items and 38 % of the HSI-Drive items
    get the other dataset's centre and scale map (14 % of all training items, from a sample of 8,000). So about a third
    of the snapshot inputs that carry the flower prior come from HSI-Drive cubes. Under the L1 loss every element pulls
    the output equally whatever its residual, so these items carry about 14 % of the training signal. The cause is that
    the pixel-independent Gaussian misfits real cubes: on cubes drawn from the mixture model itself the weights are
    always right.
  - (c) **Loss weighting.** The L1 loss on (x − centre) / scale weights each item by 1 / scale. Under the mixture the
    HSI-Drive items get 1.4 times the flower items' weight at 20–30 dB in sequential mode (1.0 at 40–60 dB). Under D_M's
    pooled prior both datasets get equal weight. This fits where D_X loses to D_M on flower monitoring items (20–35 dB),
    but not the 60 dB band.

### 5.1 The monitoring diagnostic (reported only)

The diagnostic uses the 1,600 monitoring cubes, with the trainer's epoch-0 draws in both measurement modes. It gives the
per-item RMSE of D_X, D_M and the domain's specialist (D_F epoch 85, D_V epoch 98), grouped by whether the mixture weight
was right or wrong:

| domain | mode | weight | n | D_X / spec | D_M / spec |
|---|---|---|---|---|---|
| F | sequential | right | 400 | 1.179 | 1.162 |
| F | sequential | wrong | 1 | 2.041 | 1.360 |
| F | snapshot | right | 346 | 1.026 | 0.921 |
| F | snapshot | wrong | 53 | 1.270 | 0.991 |
| V | sequential | right | 406 | 1.120 | 1.392 |
| V | snapshot | right | 249 | 1.097 | 1.028 |
| V | snapshot | wrong | 145 | 1.257 | 1.038 |

Ratios are exp of the mean per-item log ratio. D_X's excess over D_M is on the snapshot items: +11 % on the flower items
with the right weight, +28 % with the wrong weight; +7 % and +21 % on HSI-Drive. That fits reading (b). On the correctly
weighted sequential flower items, D_X and D_M are both 16–18 % from D_F, although D_M has no weights at all. That does not
discriminate between the readings, and part of it is D_F being a strong run.

Not used as evidence: D_X against the flower-only pooled-prior control D_F|P. Seed-42 D_X is 1.10 against D_F|P's seed-42
run and 0.99 against its seed-43 run; with both networks averaged over their two seeds it is 1.05. D_F|P's own two runs differ by 12 %.

A test of (b) and (c) needs retraining: D_X with the dataset label as the weight for every training item, and/or with
the per-dataset loss weights equalised. Its expected effects are a few per cent. The two D_X runs differ by only 1.4–2.8 %,
but other networks of this recipe differ by up to 14 % (seed repeat), so each arm needs at least two seeds. It would have to be pre-registered first; it is not planned.

## 6. Checks

Run on 2026-12-19 as four independent read-only checks (CPU, separate code), each followed by an adversarial re-check.

- **Numbers.** Every number of the report (649 values: cells, means, weight counts, domain sections, predictions) was
  recomputed from the records by separate code that pairs cubes by file name. The largest relative difference is
  4e-16. The bootstrap intervals were reproduced to 1e-15. The QX2 identity holds per cube to 1e-16.
- **Records.** All ten D_X records have the same ordered file list, sigma, response matrix, noise-seed scheme and
  diffusion seeds as their Phase 3d counterparts. They name one checkpoint (epoch 84, sha256 fabd81c3…, equal to the file
  on disk), the mixture prior (addd968e…) and the mixture config.
- **Provenance.**
  - Order: spec 948c9cd at 04:20:11 UTC; D_X launched at 04:20:26; seed-repeat spec 3376cf7 at 04:41; first D_X record
    at 15:24.
  - Arguments: D_X's arguments equal D_M's, compared exactly over all 40 keys, except prior, sensor config, save
    directory and device.
  - Training run: DONE = 100, no STOPPED file, checkpoints 1–100, one launch, no skipped step, the same learning-rate
    schedule as D_M. Epoch 84 is the unique minimum of the monitoring loss (0.36060, next 0.36111 at epoch 98).
  - Code: both frozen exports equal `git archive` of their commits. The training code differs from D_M's (27a0e15) only
    by the mixture branch.
  - Jobs and secrets: all 13 queue jobs exited 0, nothing was overwritten, and no secret appears in the outputs.
- **Bug hunt** (nothing found).
  - Training items: for a cube whose own weight is 1, D_X's items equal the specialist's bitwise (every channel, the
    target, the 0.02 floor, float32), through the trainer's own dataset builder.
  - Trainer: the extra weight field does not touch the network input. The input has the same 192 channels in D_M's order,
    and the logged losses reproduce.
  - Evaluation: sd_eval builds bitwise the specialist's input for D_X on test cubes of both datasets. D values of D_X,
    D_F, D_M and D_V re-run on the CPU match the records within 2e-4.
  - Mixture weights: the likelihoods equal scipy's.
  - The monitoring diagnostic was reproduced on the CPU.
- **Noted, no effect here.**
  - `check_run_args.py` compares path arguments by their last component only. D_X's raw arguments are equal anyway.
  - The working directory D_X was trained from cannot be confirmed after the fact. Its checkpoint records 948c9cd, and
    the timing shows the export was made 0.4 s before the launch.
  - The flower monitoring list, which selects every flower-trained checkpoint, contains other patches of all 45 test
    source images (206 of 800). This has been so since Phase 3, and no test cube is in it.

## 7. Limits

- **Seeds.** The verdicts are seed 42's. The seed repeat gives a second seed of every regressor, but not of the diffusion
  priors. Single runs of these regressors differ by 1.4–14 % on the same cubes, SNR-averaged. The flower-only ones moved
  most (D_F 14 %, D_F|P 12 %). D_X moved least on the flowers (1.4 %); on HSI-Drive, D_M moved 2.3 % and D_X 2.8 %.
  By the seed repeat's yardstick, the flower results are at or within seed variation.
- **D_X knows the dataset.** In the evaluated settings D_X in effect knows each test cube's dataset, which B⁺_M does not.
  With many or unlabelled datasets the mixture would have to be fitted another way.
- **Two datasets only.**
- **Snapshot-mode weights are poor** (training only).
- **D_F's provenance.** D_F was trained at an earlier commit on another machine. Its same-seed rerun on this machine is
  5 % worse (seed-repeat note).
- **B⁺ records** are Phase 3d's.

## 8. Provenance

- **Records:** `sensor/eval/p3e_X_on_{F,V}_{device1_60,device1_40,device1_30,device1_20,device2_30}_main.json` (10 files,
  methods L and D, each with every cube's mixture weights), evaluated from a frozen export of 3376cf7.
- **D_X:** `runs/regress_fam_l1_flowerdrive_mixprior_b64`, trained from a frozen export of 948c9cd; epoch 84 by
  monitoring loss.
- **Prior and config:** prior `linear_prior_mix_flower_drive.npz` (not in git; built by
  `scripts/sensor/make_mixture_prior.py`); config `sensor/config_flower_drive_mix.json`.
- **Training curves:** wandb project `Diffu_HSI`, group `phase3e_mixture_prior`.


## Addendum of 2026-12-20: six seeds on the flowers

`2026-12-19-flower-seeds-RESULTS.md` trained four more seeds (44–47) of every regressor scored on the flowers. Spec
b295074, k = 6 by ruling 2.

On the flowers:
- **D_X / D_F.** SNR-averaged, it is 1.016 [0.904, 1.141]. This is not established, and QX1's flower cells are all "undecided".
  - With seeds 42–45 only (post hoc), it would be established: 1.088 [1.021, 1.158]. The verdict depends on two slow D_F runs (seeds 46, 47).
- **QX2.** It reads "no detectable change": +0.007 [−0.109, +0.124].
- **The flower parts of §1 items 1–3 are superseded:**
  - "6–36 % worse than the flower specialist";
  - "diffusion gains on both datasets";
  - "D_X / D_F 1.129 is on the border".

On HSI-Drive:
- **D_X's gain over D_M holds at six seeds:** 0.862 [0.825, 0.902], with every seed favouring D_X.
- **On the flowers, D_X / D_M** is 1.006 [0.955, 1.060].
