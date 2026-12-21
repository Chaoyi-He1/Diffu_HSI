# Six seeds of the regressors scored on the flower cubes: Results

**Spec and pre-registration:** `docs/superpowers/specs/2026-12-19-flower-seeds-design.md`.
- It was committed as b295074, before any network of it was trained.
- Ruling 1 is in e904fa7.
- Ruling 2 is in b7d463a: at 18:54 UTC the user took the extension to k = 6, before any p3f record existed.

Results of 2026-12-20. The report is `sensor/report__p3f_flower_seeds.json`, written once by the queue at 18:05 UTC.

**Conventions** are as in Phase 3d (`2026-12-17-two-dataset-RESULTS.md`):
- RMSE is in % of the [0, 1] range.
- There are 50 flower test cubes (F, from 45 source images) and 50 HSI-Drive test patches (V, from 12 recording runs).
- A ratio is exp(mean over cubes of the log ratio).
- "SNR-averaged" means the per-cube log contrast averaged over the four device-1 SNRs.

**Intervals.** Every interval below is the spec's §3 interval:
- replicates are paired by seed;
- there is a seed part (k − 1 df) and a cube part (clustered by source image, G − 1 df);
- the df comes from Welch–Satterthwaite;
- it is a 95 % t interval.

The **primary set** uses D_F's seed-42 rerun on this machine; the **sensitivity set** uses D_F's original seed-42 run.

**What was run.**
- **Training:** seeds 44, 45, 46 and 47 of the four regressors scored on the flowers, 16 runs:
  - D_F, the flower specialist;
  - D_F|P, flowers with the pooled prior;
  - D_M, joint with the pooled prior;
  - D_X, joint with the mixture prior.
- **Evaluation:**
  - Each new run was evaluated on the 50 F test cubes at the five Phase 3d settings, with the same noise.
  - D_M and D_X were also evaluated on the 50 V test patches. That makes 120 records.
  - The seed-42 and seed-43 records are those of Phases 3, 3d and 3e and of the seed repeat.
- **Not repeated:** the diffusion priors (B⁺_F, B⁺_M). Each is one run.
- **Hardware:** the 16 runs trained on fixed GPUs 2–7, one process per GPU, from 2026-12-19 18:14 to 2026-12-20 17:15 UTC.

## 1. Result

1. **On the flowers, at six seeds, no flower effect of Phases 3d and 3e stands.**
   - **F1, the joint regressors' loss against the flower specialist:**
     - T = D_M / D_F = **1.010** [0.896, 1.139];
     - X1 = D_X / D_F = **1.016** [0.904, 1.141].
     - Neither is established, in either set. At seed 42 they were 1.15 and 1.20.
   - **F3, the main question ("does widening the data favour diffusion on the flowers?"):**
     - Q2 = **+0.013** [−0.107, +0.133], that is, B⁺ ÷ D changes by ×1.013 [0.899, 1.142];
     - QX2 = **+0.007** [−0.109, +0.124].
     - Both read "no detectable change", in both sets. At seed 42 they were −11 % and −14 %, "diffusion gains".
     - "Seeds needed" is **none** for both: even with infinitely many regressor seeds, the cube-sampling part alone (t · SE_cube ≈ 0.027) exceeds |r|.
       - This is judged at the observed r. It is not a power statement.
       - With seeds 42–45 only, the same rule gives 19 (Q2) and 5 (QX2).
       - The answer "none" comes from seeds 46 and 47 pulling r to about 0.
     - σ_B* is 0, because the intervals contain 0.
   - **F2:** Q1's and QX1's flower answers are both "undecided", and every cell is undecided.
     - At seed 42, the flower cells were "no" at 40, 30 and 20 dB, for both Q1 (Phase 3d) and QX1 (Phase 3e).
     - Q1's 40 dB cell, the one cell the seed repeat had put beyond seed variation, is 1.092 [0.954, 1.250].
     - Q1 at 60 dB is 1.049 [1.017, 1.081]. D_M is about 5 % worse than D_F in all six seeds and in both sets; the cell is "undecided" only because of the 5 % tolerance.
     - The two-dataset answers of Q1 and QX1 ("no") still stand, carried by the HSI-Drive cells.
   - **F4:** "both". S = −0.024 [−0.198, +0.151].
     - T is not established, so the share C / T (−0.71) means nothing.
   - **Settled:** all seven verdicts agree between the primary and the sensitivity set. The df = k − 1 check gives the same verdicts.
2. **Two of the six D_F runs are much worse, and the D_F recipe has the largest seed variation.**
   - Seed SD of the SNR-averaged mean log RMSE on F:

     | network | seed SD |
     |---|---|
     | D_F | **0.106** over the six primary runs, 0.111 over all seven (1.9× D_F\|P's; F(5,5) p ≈ 0.10) |
     | D_F\|P | 0.056 |
     | D_M | 0.050 |
     | D_X | 0.024 |

   - D_F seeds 46 and 47 have geometric-mean RMSEs of 2.55 % and 2.48 %. The other five D_F runs lie between 1.92 % and 2.19 %.
   - The two runs learned slower from the first epoch. Their lowest monitoring loss is 0.409 and 0.408, against 0.335–0.367.
   - An independent investigation found no systematic cause (§5).
3. **The verdicts on Q2, QX2, T and Q1 do not hinge on seeds 46 and 47. X1 does.**
   - Post hoc, with seeds 42–45 only (k = 4):
     - T = 1.073 [0.944, 1.220];
     - Q2 = ×0.954 [0.842, 1.080];
     - QX2 = ×0.941 [0.885, 1.000];
     - X1 = **1.088 [1.021, 1.158], established**, in both sets.
   - So "D_X is worse than the flower specialist" holds without the two slow D_F runs and fails with them.
   - At k = 4, QX2 sits at the edge of "diffusion gains": its upper end is +0.0003 on the log scale in the primary set.
   - The point estimates change sign between k = 4 and k = 6: Q2 −0.048 → +0.013, QX2 −0.061 → +0.007.
   - Dropping only one of the two seeds leaves every verdict null.
4. **On HSI-Drive, the mixture prior's gain is confirmed at six seeds** (reported, not judged).
   - D_X / D_M on V = **0.862** [0.825, 0.902]. Every seed favours D_X (per-seed log −0.075 to −0.187).
   - On F, D_X / D_M = 1.006 [0.955, 1.060].
5. **Predictions:** 2 of 6 held, numbers 4 and 6 (§8).

What this means, by spec §5:
- At six seeds, widening the data does not detectably favour diffusion on the flowers.
- The seed-42 flower verdicts of Phases 3d and 3e were within the regressors' seed variation.
- "Widening favours diffusion" stands for HSI-Drive only, where the seed repeat put it beyond seed variation.
- **More seeds.** At the observed estimate, no number of regressor seeds of this design would settle the flower question. That estimate is near 0 partly because of seeds 46 and 47 (item 3).
- **The null result is not evidence of no effect.** The intervals still allow −10 % to +14 % for T, Q2 and QX2.
- **Q2 and QX2 do not ask which method is better.** They ask whether widening the data shifts the comparison towards diffusion. On the flowers, B⁺ beats every regressor at 30 dB, 20 dB and on device 2 (§7).

## 2. F1 and F2: the joint regressors on the flowers

| | primary | sensitivity | seed 42 (Phase 3d / 3e) | seeds 42–45 only (post hoc) |
|---|---|---|---|---|
| T = D_M / D_F | 1.010 [0.896, 1.139] | 1.018 [0.895, 1.158] | 1.152 | 1.073 [0.944, 1.220] |
| X1 = D_X / D_F | 1.016 [0.904, 1.141] | 1.024 [0.903, 1.164] | 1.20 | 1.088 [1.021, 1.158] |

- **Per-seed T** (log, primary set), for seeds 42r, 43, 44, 45, 46, 47: +0.094, +0.053, −0.032, +0.166, −0.091, −0.133.
- Seeds 46 and 47 are negative because D_F is the slow run in those replicates.
- SE_seed is 0.047 and SE_cube is 0.006, so the interval is almost all seed variation.

**Per-cell Q1 and QX1** (primary set, ratio [interval]). The 5 % rule:
- "yes" if the upper end is ≤ 1.05;
- "no" if the lower end is > 1.05;
- "undecided" otherwise.

| cell | Q1: D_M / D_F | QX1: D_X / D_F |
|---|---|---|
| 60 dB | 1.049 [1.017, 1.081] undecided | 1.023 [0.987, 1.061] undecided |
| 40 dB | 1.092 [0.954, 1.250] undecided | 1.008 [0.878, 1.157] undecided |
| 30 dB | 0.973 [0.840, 1.126] undecided | 1.023 [0.898, 1.166] undecided |
| 20 dB | 0.934 [0.761, 1.145] undecided | 1.009 [0.841, 1.210] undecided |

The sensitivity set gives the same verdict in every cell, with ratios within 0.03.

## 3. F3, the main question

| | primary | sensitivity | seed 42 | two seeds (42, 43; primary) |
|---|---|---|---|---|
| Q2 (pooled prior) | +0.013 [−0.107, +0.133] | +0.005 [−0.123, +0.134] | −0.119, "diffusion gains" | −0.051 [−0.159, +0.057] |
| QX2 (mixture prior) | +0.007 [−0.109, +0.124] | −0.001 [−0.128, +0.127] | −0.157, "diffusion gains" | −0.074 |

- These are logs of the change in B⁺ ÷ D from the specialist pair to the joint pair. Below 0 favours diffusion.
- The two-seed column, with the seed part in the interval, already reads "no detectable change". The seed repeat had reached the same reading by its 2σ yardstick.
- **Per-seed Q2:** −0.071, −0.030, +0.055, −0.143, +0.114, +0.155.
  - The seeds disagree in sign.
  - With the B⁺ terms fixed, Q2 tracks −T.
- **The B⁺ terms are single runs.** Their own seed variation would widen these intervals further. Now that r is about 0, it cannot change the verdict.

## 4. F4, the split of the joint loss

S = 2 D_F|P − D_F − D_M = −0.024 [−0.198, +0.151]: "both" (S alone would also give "both").
- C = D_F|P − D_F = −0.007.
- X = D_M − D_F|P = +0.017.
- T is about 0, so on the flowers there is no joint loss to split.
- The pre-registered reading stays "both". Phase 3d's open question has no flower answer.

## 5. Seed variation and the D_F runs

**Mean log RMSE on F** (SNR-averaged; the report's `seed_sd` means), shown as the geometric-mean RMSE in %:

| network | 42 | 43 | 44 | 45 | 46 | 47 | SD (log) |
|---|---|---|---|---|---|---|---|
| D_F (42 = rerun; original 1.919) | 2.012 | 2.188 | 2.126 | 1.979 | 2.549 | 2.479 | 0.106 (0.111 with the original) |
| D_F\|P | 2.085 | 2.327 | 2.115 | 2.330 | 2.066 | 2.272 | 0.056 |
| D_M | 2.210 | 2.308 | 2.060 | 2.337 | 2.328 | 2.171 | 0.050 |
| D_X | 2.296 | 2.329 | 2.208 | 2.195 | 2.229 | 2.224 | 0.024 |
| B⁺_F, B⁺_M (one run each) | 1.838, 1.880 | | | | | | |

On V (reported only), the seed SDs are 0.053 for D_M and 0.028 for D_X.

**Lowest monitoring loss of the new runs** (the evaluated epoch in brackets), seeds 44 / 45 / 46 / 47:

| network | s44 | s45 | s46 | s47 |
|---|---|---|---|---|
| D_F | 0.3592 (96) | 0.3387 (98) | 0.4090 (100) | 0.4075 (99) |
| D_F\|P | 0.3043 (99) | 0.3271 (96) | 0.3016 (97) | 0.3262 (90) |
| D_M | 0.2762 (97) | 0.3064 (95) | 0.3080 (97) | 0.2842 (99) |
| D_X | 0.3563 (96) | 0.3614 (93) | 0.3636 (100) | 0.3561 (90) |

D_F s44's epoch:
- `run.log`, which prints 5 decimals, shows epochs 90 and 96 tied at 0.35919.
- The selection rule (`select_epoch`, the rule of every earlier phase) reads `train_log.jsonl` at full precision. There, epoch 96 is lower by 9.5e-7, so the records use epoch 96.

**D_F seeds 46 and 47.** An independent read-only investigation found no systematic cause. **They are valid replicates.**

- **Same setup.**
  - All seven D_F run headers are identical: 58,979,136 parameters, 9,000 training and 800 monitoring cubes, batch 8, one GPU, no resume.
  - Their `args.json` files differ only in seed, save_dir and device.
  - Seeds 44–47 were trained at b295074 on the same GPUs: s44 and s46 on GPU 6, s45 and s47 on GPU 7.
  - The training code is byte-identical across the seed-repeat and flower-seeds exports.
  - The prior, config and response-matrix hashes and the torch version are the same for all seven runs.
- **No numerical trouble.**
  - There are no non-finite steps (`skipped_nonfinite` = 0 in every epoch) and no warnings.
  - Each run was launched once.
  - The learning rate is identical at every epoch in all 25 runs.
- **What the seed changes.**
  - The initial weights: `seed_everything` runs just before the model is built.
  - The shuffle: `DistributedSampler(seed=args.seed)` shuffles with seed + epoch, so different seeds see shifted copies of one order sequence. Seed 46 at epoch e sees seed 42's order at epoch e + 4.
  - Not the measurement noise, which is drawn from `default_rng([config seed, epoch, crc32(file)])`.
  - Not the monitoring set.
  - Nothing else in the step is random: dropout is 0 and the loss is L1.
- **D_F and D_F|P with the same seed start from identical weights.**
  - The initial weights were rebuilt on the CPU for seeds 42, 45, 46 and 47, and the hashes are equal. Building the datasets draws no torch random numbers.
  - So D_F|P seeds 46 and 47 had the same start and the same data order as D_F seeds 46 and 47, and they are normal.
  - The slow runs come from an interaction between these initial weights and D_F's target, the R1-prior centre and scale.
- **Learning curves.**
  - Seeds 46 and 47 rank 6th and 7th of seven from epoch 1 on. Their epoch-1 gradient norm is the lowest: 0.50 and 0.55, against 0.63–0.83.
  - Their training loss stays higher, 0.327 and 0.324 at epoch 100 against 0.250–0.284. They under-fit; they do not over-fit.
  - Their monitoring loss flattens from about epoch 50 (0.423 → 0.409).
  - The curves are smooth, with no spikes.
- **Monitoring loss predicts the test result.** Spearman correlation of the lowest monitoring loss with the test mean log RMSE:

  | network | Spearman |
  |---|---|
  | D_F (7 runs) | 1.000 (Pearson 0.996) |
  | D_F\|P | 0.886 |
  | D_M on F | 0.943 |
  | D_M on V | 0.943 |
  | D_X on F | 0.486 |
  | D_X on V | 0.886 |

  So the two runs' test results reflect genuinely worse networks, not an evaluation artifact.
- **A mild coincidence.** If chance alone were at work, the chance that the two worst of the six primary D_F runs are both extension seeds is 1/15 (1/21 among all seven). No mechanism ties the result to the seed numbers.
- **Kept by the spec.** A run that finishes its schedule is kept.
- **The distribution is skewed.** D_F's run-to-run results look bimodal: 2 of 7 runs level off near a monitoring loss of 0.41. The spec's interval assumes normal seed effects (§11).

## 6. Reported, not judged

- **D_X / D_M:**
  - F: 1.006 [0.955, 1.060]; per-seed log +0.038, +0.009, +0.069, −0.062, −0.043, +0.024.
  - V: 0.862 [0.825, 0.902]; per-seed log −0.155, −0.149, −0.075, −0.187, −0.176, −0.146.
- **df = k − 1 check:** the same verdicts as with Welch–Satterthwaite, in both sets.
- **Two seeds only (42, 43), same method:** every verdict in both sets is already the six-seed one:
  - T and X1 not established;
  - Q1 and QX1 undecided;
  - Q2 and QX2 "no detectable change";
  - F4 "both".

  The interval takes in the seed variation directly, so the seed-42 verdicts of Phases 3d and 3e do not survive even two seeds.
  - The seed repeat's yardstick (post hoc, 2σ) had said this for Q2 and QX2.
  - It had not said it for Q1's 40 dB cell, which this method reads as "undecided" at two seeds.

## 7. Post hoc: diffusion against the regressor, with the regressor's seed variation

Not pre-registered. This section answers "which method is more accurate where" with the six flower seeds included.
- Cells show B⁺ ÷ D [95 % interval], from the same interval function.
- The regressor's seeds:
  - six for the flower networks, and for D_M and D_X on V;
  - two (42, 43) for the V specialist D_V.
- B⁺ is one run.
- Below 1, diffusion is more accurate.

| | 60 dB | 40 dB | 30 dB | 20 dB | device 2, 30 dB |
|---|---|---|---|---|---|
| F, specialists (D_F, 6) | 0.965 [0.936, 0.994] | 0.930 [0.819, 1.056] | 0.788 [0.696, 0.891] | 0.675 [0.564, 0.808] | 0.576 [0.533, 0.623] |
| F, joint D_M (6) | 1.003 [0.964, 1.044] | 0.837 [0.791, 0.885] | 0.783 [0.723, 0.848] | 0.764 [0.695, 0.840] | 0.497 [0.456, 0.542] |
| F, joint D_X (6) | 1.028 [0.985, 1.072] | 0.907 [0.873, 0.942] | 0.744 [0.715, 0.774] | 0.707 [0.649, 0.770] | 0.526 [0.487, 0.568] |
| V, specialists (D_V, 2) | 1.261 [1.178, 1.351] | 1.212 [1.103, 1.332] | 1.153 [0.968, 1.374] | 0.975 [0.548, 1.734] | 0.916 [0.790, 1.062] |
| V, joint D_M (6) | 1.201 [1.123, 1.284] | 0.946 [0.872, 1.026] | 0.854 [0.765, 0.955] | 0.634 [0.572, 0.704] | 0.545 [0.469, 0.632] |
| V, joint D_X (6) | 1.186 [1.115, 1.263] | 1.114 [1.036, 1.198] | 1.060 [0.969, 1.160] | 0.794 [0.732, 0.861] | 0.884 [0.787, 0.993] |

- **On the flowers, the specialist comparison favours diffusion more at six seeds than it did with the original seed-42 run.**
  - The original run is the best of the seven D_F runs, so single-run comparisons flattered the flower regressor.
  - 40 dB: 1.039 → 0.930. 30 dB: 0.910 → 0.788. 20 dB: 0.905 → 0.675.
- **The flower shift comes partly from seeds 46 and 47.**
  - With seeds 42–45 only, the cells are 0.971, 1.001, 0.844 [0.770, 0.925], 0.751 [0.690, 0.818] and 0.589.
  - The 30 and 20 dB advantage of diffusion holds without the two slow runs.
- **On HSI-Drive, diffusion is never detectably better than the specialist regressor.**
  - The regressor wins at 60 and 40 dB.
  - At 30 dB, 20 dB and device 2, the 2-seed intervals contain 1.
- **Against the joint regressors on HSI-Drive,** diffusion wins at 20 dB and on device 2.
  - Against D_X, the better joint regressor there, the regressor also wins at 40 dB.
  - On device 2 against D_X the result is borderline: 0.884 [0.787, 0.993].
- **Device 2, where no network was trained,** favours diffusion in every flower row.
- **B⁺ is one run.** Its run-to-run variation is not in these intervals.
  - Cells with small margins would likely not survive it: the flower 60 dB specialists, V device 2 against D_X, and V 40 dB against D_M.
  - The large ones likely would: flower device 2, flower 30 and 20 dB, and V 60 dB.

The values are in `sensor/diag__p3f_who_better.json`.
- It is written once by `scripts/sensor/posthoc_who_better.py`, from the records, using `compare_flower_seeds.interval`.
- It also holds the seeds-42–45 verdicts and each run's geometric-mean RMSE.
- Two independent recomputations with separate code agree.

## 7a. Post hoc: each joint network against each dataset's specialist (added 2026-12-21)

Added for the conclusion page's section "one model for both". Ratio = joint network / that dataset's specialist; > 1 means
the joint network is worse.

- Diffusion: B⁺_M / B⁺_spec, one run per prior, so the interval holds the cube part only.
- Regressors: paired by seed with `compare_flower_seeds.interval`.
  - Flowers: seeds 42–47, with D_F's seed 42 the rerun.
  - HSI-Drive: seeds 42 and 43, because D_V has two seeds. The seed part therefore has 1 df, and the Welch df is 1.2–1.7
    in the cells that cross 1.

| Setting | F: B⁺_M / B⁺_F | F: D_M / D_F (6) | F: D_X / D_F (6) | V: B⁺_M / B⁺_V | V: D_M / D_V (2) | V: D_X / D_V (2) |
|---|---|---|---|---|---|---|
| 60 dB | 1.090 [1.061, 1.120] | 1.049 [1.017, 1.081] | 1.023 [0.987, 1.061] | 1.020 [0.956, 1.087] | 1.082 [1.035, 1.132] (per seed 1.071, 1.094) | 1.091 [0.815, 1.459] (per seed 1.052, 1.131) |
| 40 dB | 0.983 [0.959, 1.008] | 1.092 [0.954, 1.250] | 1.008 [0.878, 1.157] | 1.040 [0.984, 1.100] | 1.347 [1.146, 1.584] (per seed 1.298, 1.399) | 1.166 [0.889, 1.529] (per seed 1.117, 1.216) |
| 30 dB | 0.967 [0.938, 0.997] | 0.973 [0.840, 1.126] | 1.023 [0.898, 1.166] | 1.037 [0.942, 1.142] | 1.414 [0.950, 2.106] (per seed 1.331, 1.503) | 1.127 [0.866, 1.468] (per seed 1.078, 1.179) |
| 20 dB | 1.058 [1.010, 1.107] | 0.934 [0.761, 1.145] | 1.009 [0.841, 1.210] | 1.027 [0.968, 1.090] | 1.602 [0.747, 3.439] (per seed 1.464, 1.754) | 1.256 [0.570, 2.768] (per seed 1.153, 1.368) |
| device 2, 30 dB | 0.924 [0.896, 0.954] | 1.071 [1.025, 1.118] | 1.013 [0.959, 1.069] | 1.079 [0.994, 1.172] | 1.797 [1.446, 2.234] (per seed 1.705, 1.895) | 1.103 [0.863, 1.409] (per seed 1.060, 1.148) |

- **A flowers-only model is no single model for both.** On HSI-Drive it has 4.0–5.5 times the specialist's error, for
  both D and B⁺ (`report__p3d_two_domains.json`, cross; the regressor there is seed 42 only).
- **Joint diffusion changes little.**
  - Flowers: −7.6 % to +9.0 % (exactly +9.05 % at 60 dB). The 60 dB +9 % and 20 dB +6 % exclude 1; so do the 30 dB −3 % and device 2 −8 %.
  - HSI-Drive: +2 % to +8 %, and every interval contains 1.
  - Each prior is one run. The regressors' seed-to-seed spread (1–14 %) suggests that differences of this size need
    repeat runs before they are read as effects, so the conclusion page does not colour these rows.
- **Joint regressors on the flowers: no clear effect.**
  - D_M is above 1 at 60 dB (+5 %) and on device 2 (+7 %). Every D_X interval and the other D_M intervals contain 1,
    reaching up to 1.21–1.25.
  - The sensitivity set (D_F seed 42 = original run) gives the same classification.
  - With seeds 42–45 only, D_X / D_F is established worse (section 7); the six-seed null depends on seeds 46 and 47.
- **Joint regressors on HSI-Drive: worse in every cell, for both seeds.**
  - Per seed, D_M runs 1.07–1.90 and D_X 1.05–1.37.
  - With seed variation in the interval, three D_M cells exclude 1: 60 dB, 40 dB and device 2. D_M at 30 and 20 dB and
    all five D_X cells cross 1, because two seeds give almost no df.
  - The pre-registered two-seed verdicts (`report__p3s_seed_repeat.json`, S3) judge against the 5 % tolerance, with a
    seed-averaged, cube-only SE:
    - D_M: undecided at 60 dB, "no" at 40, 30 and 20 dB.
    - D_X: "no" at all four device-1 SNRs.
    - Device 2: reported only.
  - SNR-averaged, D_M is 1.348 and D_X 1.158 times D_V. The seed-repeat note's post hoc yardstick puts these at 9.4 σ
    and 4.6 σ.
  - The conclusion page marks these cells "worse in both runs" (both per-seed ratios > 1), a state distinct from the
    interval-based one.
- **D_X recovers much of D_M's loss on HSI-Drive.** It is 0.862 [0.825, 0.902] times D_M, with all six seeds favouring
  D_X, and about equal at 60 dB (1.012 [0.981, 1.044]). It is still worse than the specialist.

The values are in `sensor/diag__p3f_joint_vs_specialist.json`.
- It is written once by `scripts/sensor/posthoc_joint_vs_specialist.py` (commit 3c9a512).
- It also holds the sensitivity variant and each model's geometric-mean RMSE per setting. In that block, L is the L of
  the D_M records (the pooled-prior linear estimate), and B_spec and B_M are B⁺.
- An independent recomputation with separate statistics code agrees to 5e-15. It checks all 650 fields and the 110
  numbers on the page, and cross-checks the F2 cells of this report, the S3 cells of the seed-repeat report and the Bp
  cells of the two-dataset report.

## 8. The predictions (spec §4)

| | prediction | outcome |
|---|---|---|
| 1 | F1: T and X1 both established (primary) | **failed**: T 1.010 [0.896, 1.139], X1 1.016 [0.904, 1.141] |
| 2 | F2: Q1 "no", with the 40 dB cell the only "no" cell; QX1 "undecided" | **failed**: Q1 "undecided" (no "no" cell); the QX1 part held |
| 3 | F3: Q2 and QX2 both "diffusion gains" | **failed**: both "no detectable change" |
| 4 | F4: "both" | **held** |
| 5 | settled: Q1 settled, X1 not settled, Q2 not settled | **failed**: all seven settled (both sets agree on every verdict) |
| 6 | seed SDs: both flower-only networks above both joint ones | **held**, narrowly: 0.106 and 0.056 against 0.050 and 0.024 (D_F\|P against D_M: variance ratio 1.29, p ≈ 0.39) |

- The predictions projected the 42 / 43 pair's means and seed SDs to four seeds. Two things broke them:
  - the means moved towards 0 as seeds were added;
  - D_F's two slow runs at seeds 46 and 47 raised its seed SD from 0.059 to 0.106.
- Prediction 6 held by a small margin for D_F|P against D_M (0.056 against 0.050).
- Prediction 6 is the one pattern that bears on the design of further work: the flower-only recipe is the unstable one.

## 9. What the outcomes mean

**Spec §5's readings for F3 "no detectable change" apply.**
- At six seeds, widening the data does not detectably favour diffusion on the flowers.
- The seed-42 flower verdicts of Phases 3d and 3e were within the regressors' seed variation.
- The main answer stands for HSI-Drive only.
- "Seeds needed" is "none" for Q2 and QX2 in both sets. So more regressor seeds of this design would not decide the question.
- A further extension would need a new pre-registration and is the user's decision (spec §5). This result gives no reason for one.

**F1 is not established.** SNR-averaged, one regressor for both datasets is not detectably worse than the flower specialist on the flowers.
- Phase 3d's flower statements on the joint regressor's loss (4–25 % per cell) rest on the one seed-42 D_F run, which is the best of seven.
- At 60 dB, D_M is about 5 % worse in every seed: 1.049 [1.017, 1.081].
- For D_X, the verdict depends on the two slow D_F runs (§1, item 3).

**Statements of earlier notes that this result qualifies.** Each of those notes gets an addendum pointing here.
- **Phase 3d** (`2026-12-17-two-dataset-RESULTS.md`):
  - the flower parts of §1 item 1 ("4–25 % higher on the flowers") and item 3 (B⁺ / D falls by 11 % on F, "diffusion gains on both domains");
  - in the 2026-12-19 addendum: "item 1 holds at 40 dB and is borderline elsewhere", "The Q1 cell at 40 dB ('no') is beyond it under every choice of σ", and "Item 3 points the same way at both seeds";
  - §10: "still loses to the specialists (QX1 'no')", for the flowers.
- **Phase 3e** (`2026-12-19-mixture-prior-RESULTS.md`):
  - the flower parts of §1 item 1 ("6–36 % worse than the flower specialist") and item 2 ("diffusion gains on both datasets");
  - item 3 ("D_X / D_F 1.129 is on the border");
  - the QX1 flower cells of §3.
- **Seed repeat** (`2026-12-19-seed-repeat-RESULTS.md`):
  - §1 item 5 and §6: "holds for D_M at 40 dB beyond seed variation";
  - "Outside the yardstick, and so robust: … On the flowers: Phase 3d's Q1 cell at 40 dB";
  - "points the same way at both seeds".
- `docs/HANDOFF.md` §12 says the same in Chinese.
- **Not affected:** the single-model statements (Phase 3d §1 item 4, Phase 3e QX3) still agree with six D_M seeds.

**F4 "both".** On the flowers there is nothing to split, so Phase 3d's open question has no answer there.

**HSI-Drive is not re-examined here.** Its statements stand as the seed repeat left them, beyond its yardstick. D_X's gain over D_M is now seen at six seeds.

## 10. Checks

Run on 2026-12-20 as four independent read-only checks: the recompute, integrity and provenance, the D_F runs (§5), and the reading. They used separate code, ran on the CPU, and modified nothing.

The reading check found statements in my first draft of this note and of the plain-language page that were too strong. They are corrected here:
- **Seeds 46 and 47.** The draft said the verdicts do not depend on these two seeds. X1 does.
- **"Seeds needed: none".** The draft took it to mean the question is not underpowered.
- **HSI-Drive.** The draft said diffusion is better there too under strong noise and on device 2. It is not, against the specialist.
- **Low noise on the flowers.** The draft said the regressor does not lose there. The flower 60 dB specialist cell slightly favours diffusion.

- **Numbers.**
  - Every field of the report was recomputed by separate code written from spec §3, §5 and §7: 1,638 numeric and 205 string or bool fields.
  - The largest relative difference is 1.8e-15, and no verdict differs.
  - The clustered SE agrees with `paired_stats.cluster_se` to 4e-16 in 561 checks.
  - Every formula matches the spec: the SNR averaging, the seed-42 run of each set, the interval, the thresholds, F4 under ruling 1, where the seeds-needed search starts and its "none" test, and σ_B*.
  - Minor points with no effect on any result:
    - `seed_sd.F_on_F.sd_all_five` is the SD over all seven D_F runs, which is how "all five" reads after ruling 2.
    - The two-seed `seeds_needed` search starts at 4. Starting at 2 gives the same values.
- **Integrity.**
  - All 120 records are present.
  - Each record's setting equals that of its seed-42 record: noise σ, SNR, device, response-matrix sha, seed scheme, sensor-config sha, prior sha and kind, mixture weights, file-list sha, K, steps and guidance.
  - Every record lists the 50 test cubes in order. D_F's original seed-42 records hold them as a subset of 200.
  - L per cube equals the seed-42 record's: the largest difference is 0 on the mean RMSE and 4e-12 over all L metrics.
  - There is no NaN or inf in L, D or the 10 B⁺ records, and every D is positive.
  - Each run names one checkpoint: the lowest-monitoring-loss epoch by the coded rule (§5, D_F s44).
  - The sha256 of all 16 new and 9 seed-42/43 checkpoint files match the records, and all 25 are distinct.
- **Provenance.**
  - b295074 (18:11:52 UTC) and b7d463a (18:54:17) both precede the first p3f record (12-20 17:25:33).
  - The first eight runs started at 18:12. The seed-46/47 runs launched from 12-20 05:26.
  - Each run's arguments equal its seed-43 reference's, except seed, save_dir and device.
  - Each run was launched once; DONE holds 100, and there is no STOPPED file.
  - The launch logs record exactly one compute process after every launch.
  - The GPU timeline, rebuilt from the run directories, has no overlap. The gaps between runs were 3.6–7.0 min.
  - `frozen_p3f` and `frozen_p3f2` equal `git archive` of b295074 and of e904fa7.
  - report.git_head is e904fa7. The report was written at 18:05:19, after the last record (18:03:42).
  - The queue ran 137 jobs, all with exit status 0.
- **Not checked.**
  - The launch checks count processes 150 s after a launch. They cannot show whether another user's job used one of these GPUs in between.
  - The D, L and B⁺ values inside the records were not re-evaluated on a GPU.

## 11. Limits

- **Six seeds of the regressors, one run of each diffusion prior.**
  - The B⁺ side of Q2 and QX2, and every cell of §7, rest on one run.
  - At r ≈ 0 this cannot change F3's verdict, but it widens §7's cells.
- **The interval is slightly anti-conservative** (spec §6: about 94 % coverage). The df = k − 1 check gives the same verdicts.
- **D_F's seed effect is not normal.** With two slow runs out of seven, a normal seed effect is a rough model, and the X1 verdict depends on those two runs.
- **Pairing by seed did little for D_F.**
  - D_F's per-seed means barely move with the other networks' (Pearson −0.19 against D_F|P, 0.05 against D_M, −0.12 against D_X).
  - SD(c_s) for T is 0.115 paired and 0.117 unpaired.
  - Its seed variation therefore passes almost fully into T and Q2.
  - The seeds' data orders are shifted copies of one sequence (§5), so the replicates differ mainly in their initial weights.
- **HSI-Drive.** The V specialists have two seeds, so no V verdict is taken here.
- **Scope.** As before: two datasets, one network size, 100 epochs, a simulated sensor.

## 12. Provenance

- **Runs** (`runs/`, not in git), trained from the frozen export of b295074 (`Diffu_results/frozen_p3f`):
  - D_F: `regress_fam_l1_s{44..47}_b64`;
  - D_F|P: `regress_fam_l1_flower_pooledprior_s{44..47}_b64`;
  - D_M: `regress_fam_l1_flowerdrive_s{44..47}_b64`;
  - D_X: `regress_fam_l1_flowerdrive_mixprior_s{44..47}_b64`.

  The evaluated epochs are in §5.
- **Records:** `sensor/eval/p3f_{F,PF,M,X}_s{44..47}_on_{F,V}_{setting}_main.json`, 120 files with methods L and D.
  - They were evaluated 2026-12-20 17:25–18:05 UTC by `scripts/sensor/queue_flower_seeds.py`, from the frozen export of e904fa7 (`Diffu_results/frozen_p3f2`).
- **Report:** `sensor/report__p3f_flower_seeds.json` (git_head e904fa7).
- **Training curves:** wandb project `Diffu_HSI`, group `phase3f_flower_seeds`, mirrored during training.
- **Plain-language page:** `docs/conclusion_report.zh.html`.
