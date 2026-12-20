# Seed repeat of the six sensor regressors (Phases 3d and 3e): Results

Spec and pre-registration: `docs/superpowers/specs/2026-12-19-seed-repeat-design.md` (committed as 3376cf7 before any
network of the repeat was trained and before any Phase 3e test record). Results of 2026-12-19, report
`sensor/report__p3s_seed_repeat.json` (written once by the queue at 16:01 UTC).

Conventions as in Phase 3d (`2026-12-17-two-dataset-RESULTS.md`): RMSE in % of the [0, 1] range; 50 flower test cubes
(F, 45 source images) and 50 HSI-Drive test patches (V, 12 recording runs); a ratio is exp(mean over cubes of the log
ratio), "± SE" its clustered SE on the log scale (cube sampling only), a decision at 2 SE. Device 1, sequential mode,
unless device 2 is named.

**What was run.**
- Every regressor was trained a second time with seed 43:
  - D_F, D_V: the specialists;
  - D_M: the joint regressor with the pooled prior;
  - D_F|P, D_V|P: one domain with the pooled prior (the centre control);
  - D_X: the joint regressor with the mixture prior (Phase 3e).
- D_F's seed-42 recipe was also retrained on this machine ("the rerun").
- The seed sets the initial weights and the order of the training cubes. The measurement noise is the same in every
  run. The runs set no deterministic flag and train in bf16, so even a same-seed rerun differs.
- The diffusion priors were not repeated.
- "SNR-averaged" below means exp of the per-cube log ratio averaged over the four device-1 SNRs.

## 1. Result

1. **Seed variation is far larger than predicted** (prediction 1 failed).
   - A network's seed-43 run differs from its seed-42 run by 1.4–14 % on the same test cubes (SNR-averaged). Seven of the
     eight network-domain values exceed the 2 % predicted. Per setting the difference reaches 27 % (D_F at 20 dB).
   - The seed SD of a network's mean log RMSE is σ = 0.050 (flowers 0.063, HSI-Drive 0.032; 0.040 without D_F),
     against ≤ 0.01 predicted. σ is estimated from 4 values per domain, so its 95 % range is wide: flowers [0.038, 0.18],
     HSI-Drive [0.019, 0.092].
   - D_F's 14 % includes a change of machine and commit; its part on this machine alone is 8.8 %.
   - D_V's seed-43 run is the better one (0.926).
2. **Three runs of the D_F recipe span 14 %; the seed-42 run is the best.**
   - It ties the same-seed rerun on this machine at 60 and 40 dB. It is better at 30 dB, 20 dB and on device 2 (log
     +0.045, +0.148, +0.044); the rerun is 4.9 % worse SNR-averaged.
   - Seed 43 is another 8.8 % worse than the rerun, fairly evenly across the SNRs.
   - With one run per condition, the machine and commit, the seed and plain run-to-run noise cannot be told apart.
3. **Which part of the joint regressor's loss is larger, the pooled prior or the mixing, is not settled on either dataset**
   (S2, the main question). The pre-registered reading for "not settled" applies: both parts contribute, about half each.
   Post hoc, the two datasets differ:
   - **HSI-Drive:** both parts are clearly positive in all eight choices of one seed per network. The share of the pooled
     prior is 0.63 [0.45, 0.82]; seven of the eight single-seed shares lie above one half, and the lowest is 0.499.
   - **Flowers:** two seeds determine neither the split nor even the signs of the two parts. The joint regressor's whole
     loss is only 1.6 seed SDs (§3).
4. **Every earlier answer is unchanged on two seeds** (S3, whose rule counts cube sampling only; prediction 3 held).
   - Phase 3d: Q1 "no"; Q2 "diffusion gains" on both datasets (F −0.074 ± 0.014, V −0.268 ± 0.036).
   - Phase 3e: QX1 "no"; QX2 "diffusion gains" on both datasets (F −0.098 ± 0.014, V −0.116 ± 0.031).
   - Three cell verdicts move: Phase 3d Q1 F 30 dB, from "no" to "undecided"; Phase 3e QX1 V 60 dB and V 30 dB, from
     "undecided" to "no". By spec §5 the seed-42 verdicts of these cells stand as taken and are marked not robust to the
     regressor's seed.
5. **By the spec's yardstick, applied post hoc, the results on HSI-Drive are beyond seed variation; on the flowers the
   move towards diffusion is not.** The yardstick (spec §5): differences between regressors within about 2 σ are not read
   as design effects.
   - **HSI-Drive.** The joint regressors' loss (9.4 σ and 4.6 σ), D_X's gain over D_M (4.8 σ) and Q2 (combined z 5.0–5.5)
     clear it comfortably. QX2 clears it narrowly (combined z 2.3–2.6).
   - **Flowers, widening favours diffusion.** Q2 and QX2 stay below 2 under every choice of σ (combined z 1.2–1.95).
   - **Flowers, the joint regressors' loss.** It is on the border:
     - SNR-averaged, D_M / D_F is 1.6 σ and D_X / D_F 1.9 σ with the pre-registered σ_F. Without D_F's machine part in
       σ_F they are 2.0 and 2.5 σ.
     - Q1 and QX1 are decided per cell. Phase 3d's F 40 dB cell ("no") is 2.5–2.9 σ under every choice of σ. Phase 3e's
       F 20 dB cell is 3.1 σ with σ_F but 1.9 with the seed SD measured at 20 dB.
   - **Consequence.**
     - On HSI-Drive, "one regressor for both is worse" and "widening favours diffusion" are established.
     - On the flowers, "one regressor for both is worse" holds for D_M at 40 dB and is borderline elsewhere. "Widening
       favours diffusion" points the same way at both seeds but is not established (§6).

## 2. S1, seed variation

seed-43 run / seed-42 run on the same cubes:

| network on domain | 60 dB | 40 dB | 30 dB | 20 dB | device 2 | SNR-averaged (log ± SE) | evaluated epochs (s42, s43) |
|---|---|---|---|---|---|---|---|
| D_F on F | 1.043 | 1.098 | 1.159 | 1.274 | 1.128 | 1.140 (+0.131 ± 0.009) | 85, 93 |
| D_F\|P on F | 1.016 | 1.121 | 1.171 | 1.162 | 1.035 | 1.116 (+0.110 ± 0.006) | 96, 100 |
| D_M on F | 1.047 | 1.050 | 1.034 | 1.045 | 1.039 | 1.044 (+0.043 ± 0.007) | 99, 98 |
| D_X on F | 1.044 | 1.011 | 0.989 | 1.015 | 1.019 | 1.014 (+0.014 ± 0.006) | 84, 88 |
| D_V on V | 0.973 | 0.955 | 0.922 | 0.858 | 0.931 | 0.926 (−0.077 ± 0.013) | 98, 85 |
| D_V\|P on V | 1.027 | 1.024 | 1.017 | 1.058 | 1.017 | 1.031 (+0.031 ± 0.005) | 99, 100 |
| D_M on V | 0.993 | 1.030 | 1.041 | 1.028 | 1.034 | 1.023 (+0.023 ± 0.008) | (as above) |
| D_X on V | 1.046 | 1.040 | 1.009 | 1.018 | 1.008 | 1.028 (+0.028 ± 0.009) | (as above) |

Every value differs from zero beyond cube sampling; the smallest is D_X on F at 2.2 SE.

σ = sqrt(mean d² / 2) over the SNR-averaged log values d:

| pooled (8 values, 6 training pairs) | without D_F | flowers (4) | flowers without D_F | HSI-Drive (4) |
|---|---|---|---|---|
| 0.050 | 0.040 | 0.063 | 0.049 | 0.032 |

**The three runs of the D_F recipe** (mean RMSE; log ratio per cell):

| | 60 dB | 40 dB | 30 dB | 20 dB | device 2 | SNR-averaged |
|---|---|---|---|---|---|---|
| seed 42 (other machine) / rerun / seed 43 | 1.055 / 1.045 / 1.104 | 1.815 / 1.814 / 1.979 | 2.435 / 2.542 / 2.815 | 3.080 / 3.566 / 3.906 | | |
| rerun / seed 42 | −0.011 ± 0.011 | +0.008 ± 0.014 | +0.045 ± 0.010 | +0.148 ± 0.012 | +0.044 ± 0.011 | 1.049 (+0.047 ± 0.009) |
| seed 43 / rerun | +0.054 | +0.086 | +0.102 | +0.094 | | 1.088 (+0.084 ± 0.008) |

Lowest monitoring loss: seed 42 0.3348, rerun 0.3467, seed 43 0.3666 (epochs 85, 98, 93). The monitoring cubes rank the
three runs as the test cubes do. The monitoring losses of the other pairs agree in direction with the test cubes: D_V
seed 43 is better (0.3057 against 0.3194), D_F|P seed 43 worse (0.3309 against 0.3057).

Among these runs the two flower-only regressors moved most between seeds (D_F 14 %, of which 8.8 % on this machine;
D_F|P 12 %), the joint ones least (D_M 4.4 %, D_X 1.4 % on the flowers). With one pair per network this is an observation,
not a measured difference in seed variance. A variance-ratio test gives p ≈ 0.07–0.10, and the grouping was chosen after
seeing the data. On HSI-Drive only D_V shows it. The joint networks also take twice the steps per epoch.

## 3. S2, the centre control on two seeds

Each network's per-cube log RMSE is averaged over its two seeds (D_F: seed 42 and 43, not the rerun). C =
log(D_control / D_spec), X = log(D_M / D_control), T = C + X, over the four device-1 SNRs.

| domain | T | C | X | share = C / T | bootstrap only (cubes) | with seed variation (delta method) | verdict | 8 single-seed shares | settled |
|---|---|---|---|---|---|---|---|---|---|
| F | 1.102 (+0.097 ± 0.009) | 1.075 (+0.072 ± 0.008) | 1.026 (+0.025 ± 0.006) | 0.741 | [0.631, 0.850] centre | [−0.397, 1.879] | both | −4.77 … 6.06 | no |
| V | 1.348 (+0.299 ± 0.025) | 1.209 (+0.189 ± 0.018) | 1.116 (+0.109 ± 0.008) | 0.634 | [0.605, 0.656] centre | [0.448, 0.819] | both | 0.499 … 0.746 | no |

(Seed 42 alone, Phase 3d note §9: F 0.587 [0.504, 0.668], V 0.544 [0.502, 0.580], both "centre".)

- **Flowers: the F interval is not valid** (post hoc: Fieller, the simulation and the C and X ranges below are not in the
  spec).
  - The delta method needs T's seed SD to be small against T. Here it is σ_F = 0.063 against T = 0.097.
  - By Fieller's method the 95 % set for the share is the whole real line. A simulation of normal seed shifts gives
    P(T ≤ 0) = 6 % and a 2.5–97.5 % range of [−2.6, 4.7].
  - Across the eight seed choices, C runs from −0.048 to +0.193 and X from −0.051 to +0.102.
  - The extreme shares come from pairing D_F's seed-43 run with D_M's seed-42 run, where T = +0.010.
  - The pre-registered verdict ("both", not settled) stands. The interval should not be quoted as one, and two seeds do
    not determine the flower split.
- **HSI-Drive: the interval is valid** (post hoc, Fieller [0.445, 0.830]).
  - C is positive in all eight seed choices (0.136–0.243), and so is X (0.083–0.136).
  - The pooled prior is probably the larger part, but not by the pre-registered rule.

Per setting (two seeds):

| setting | F: C / X / T | V: C / X / T |
|---|---|---|
| 60 dB | 1.018 / 1.023 / 1.042 | 0.980 / 1.105 / 1.082 |
| 40 dB | 1.153 / 1.018 / 1.174 | 1.211 / 1.113 / 1.347 |
| 30 dB | 1.049 / 1.020 / 1.069 | 1.274 / 1.110 / 1.414 |
| 20 dB | 1.084 / 1.041 / 1.128 | 1.411 / 1.135 / 1.602 |
| device 2, 30 dB | 1.100 / 1.010 / 1.111 | 1.687 / 1.065 / 1.797 |

Two statements of Phase 3d §9.2 change, both post hoc:

- **V 60 dB.** The control's gain over the specialist at 60 dB does not repeat (seed 43: C +0.007 ± 0.014; two seeds
  0.980, −0.020 ± 0.013). It was a property of the seed-42 pair. The other prediction of the scale-map mechanism offered
  for it, C growing as the SNR falls on V, holds at seed 43 (+0.007, +0.226, +0.291, +0.449).
- **F 40 dB.** The flower C at 40 dB is much larger than at 30 dB at both seeds (0.132 against 0.042, 0.153 against
  0.053), so it is not a property of one D_F run.
  - A weak hint of the cause: against the reference B⁺_F, from 60 to 40 dB, the networks with the flower prior R1 move by
    −0.05 to +0.04, while the pooled-prior networks rise by +0.05 to +0.14. L_pooled / L_R1 peaks at 40 dB (1.37).
  - At seed 42, part of the peak is a dip of D_F at 40 dB, seen in both seed-42 D_F runs.

## 4. S3, the earlier verdicts on two seeds

Each regressor is averaged over its two seeds; B⁺ is unchanged (one seed).

| | seed 42 (as taken) | two seeds |
|---|---|---|
| Phase 3d Q1 (D_M / D_spec), F 60/40/30/20 dB | 1.040 u, 1.200 no, 1.132 no, 1.246 no | 1.042 u, 1.174 no, **1.069 u**, 1.128 no |
| Phase 3d Q1, V | 1.071 u, 1.298 no, 1.331 no, 1.464 no | 1.082 u, 1.347 no, 1.414 no, 1.602 no |
| Q1 answer | no | no |
| Phase 3d Q2 delta, F | −0.119 ± 0.017 diffusion gains | −0.074 ± 0.014 diffusion gains |
| Phase 3d Q2 delta, V | −0.218 ± 0.035 diffusion gains | −0.268 ± 0.036 diffusion gains |
| Phase 3e QX1 (D_X / D_spec), F | 1.063 u, 1.162 no, 1.220 no, 1.360 no | 1.063 u, 1.116 no, 1.127 no, 1.214 no |
| Phase 3e QX1, V | 1.052 u, 1.117 no, 1.078 u, 1.153 no | **1.091 no**, 1.166 no, **1.127 no**, 1.256 no |
| QX1 answer | no | no |
| Phase 3e QX2 delta, F | −0.157 ± 0.015 diffusion gains | −0.098 ± 0.014 diffusion gains |
| Phase 3e QX2 delta, V | −0.064 ± 0.027 diffusion gains | −0.116 ± 0.031 diffusion gains |
| device 2 (reported only): Q1 F / V | 1.157 / 1.705 | 1.111 / 1.797 |
| device 2: QX1 F / V | 1.092 / 1.060 | 1.038 / 1.103 |

(u = undecided; bold = a cell verdict that differs from seed 42.)

On the flowers the regressor-against-specialist ratios shrink on two seeds, because the seed-42 D_F was the strong run.
The exception is 60 dB, where D_M / D_F grows slightly (1.040 → 1.042) and D_X / D_F is unchanged (1.063). On HSI-Drive
the ratios grow, because the seed-42 D_V was the weaker one.

The flower verdicts are also fragile to the choice of runs. These are post hoc combinations, each regressor one seed:

| specialist / joint runs | Phase 3d Q2, F | Phase 3e QX2, F | Q1 and QX1, F |
|---|---|---|---|
| D_F seed 43 with the seed-42 joint networks | +0.013 ± 0.014 | −0.025 ± 0.014 | |
| all at seed 43 | −0.030 ± 0.013 | −0.040 ± 0.014 | QX1 F cells all undecided; Q1 F at 30 and 20 dB "yes" (1.010, 1.022) |
| the rerun with the seed-42 joint networks | −0.071 ± 0.015 | −0.109 ± 0.013 | |

The first row reads "no detectable change" for both deltas. On HSI-Drive every combination gives "diffusion gains" (Q2
−0.218 to −0.318, QX2 −0.064 to −0.169).

**With the seed variation added** (post hoc, by spec §5's yardstick):
- Method: the seed SD of a difference between two seed-averaged networks is σ. It is combined with the cube SE.
- The yardstick in seed SDs:

| | value (two seeds) | in units of σ | combined z |
|---|---|---|---|
| Phase 3d T, joint regressor's loss | F +0.097, V +0.299 | F 1.6–2.0, V 9.4 | |
| Phase 3e D_X / D_spec | F +0.121, V +0.147 | F 1.9–2.5, V 4.6 | |
| D_X / D_M | F +0.024, V −0.152 | F 0.4, V 4.8 | |
| Q2 delta | F −0.074, V −0.268 | F 1.2–1.5, V 8.4 | F 1.2–1.5, V 5.0–5.5 |
| QX2 delta | F −0.098, V −0.116 | F 1.6–2.0, V 3.6 | F 1.5–1.95, V 2.3–2.6 |
| Phase 3d Q1, F 40 dB cell ("no") | +0.161 | F 2.6–2.9 | F 2.5–2.8 |
| Phase 3e QX1, F 20 dB cell ("no") | +0.194 | F 1.9–3.1 | F 1.8–2.9 |

- The ranges come from the choice of σ:
  - σ_F with or without D_F, or with D_F's same-machine part only;
  - for a single cell, also the seed SD measured at that SNR;
  - per-network σ for V.
- Q2 and QX2 are SNR-averaged. Q1 and QX1 are decided per cell, so their single cells matter. The Phase 3d F 40 dB cell
  clears 2 σ under every choice; the Phase 3e F 20 dB cell does only with the pooled σ_F.
- The spec expected Q2's margin to be 8–15 seed SDs. Measured as (|Q2| − 2 SE) / σ it is 0.8 on the flowers and 6.1 on
  HSI-Drive.

## 5. The predictions (spec §4)

| | prediction | outcome |
|---|---|---|
| 1 | every \|d\| ≤ 0.02 and pooled σ ≤ 0.01, with and without D_F | **failed**: largest \|d\| 0.131 (D_F), 0.110 without D_F (D_F\|P); σ 0.050, 0.040 without D_F; 7 of 8 \|d\| above 0.02 |
| 2 | the seed-averaged share between 0.45 and 0.65 on both domains, and which part is larger not settled on at least one | **failed**: F's share is 0.741. Its second part held: not settled on either |
| 3 | QX1's answer and both QX2 verdicts unchanged on two seeds | **held** (and Q2, not graded, also unchanged) |

Prediction 1 rested on the only seed repeat on record: another task's regressor (near noise-free ×4 down-sampling),
which differed by 0.4–1.6 % on the same cubes. The sensor regressors differ by up to 14 % averaged over the SNRs.

## 6. What the outcomes mean

- **S2: not settled** (spec §5). The pre-registered reading is "both, about half each", and no further seeds are planned
  unless the user asks. Post hoc, the two datasets differ:
  - HSI-Drive: both parts are clearly positive, and the pooled prior leans larger (0.63).
  - Flowers: the split is not determined at all.
- **S3: the answers of Phases 3d and 3e are unchanged on two seeds, but their weight differs by dataset.**
  - **HSI-Drive, beyond seed variation:**
    - one regressor for two datasets is worse than the specialist, with the pooled prior (1.35) and with the mixture
      prior (1.16);
    - the mixture prior recovers about half of the pooled prior's loss or more (post hoc remaining share 0.49 on two
      seeds, 0.35–0.61 across seed choices; 0.38 at seed 42, pre-registered);
    - widening the data moves the comparison towards the diffusion prior (Q2, QX2).
  - **Flowers:**
    - "Widening favours diffusion" rests on differences of 1.2–1.95 seed SDs. It is neither established nor refuted
      there: the point values point the same way at both seeds, and one pairing of runs reads "no detectable change".
    - "One regressor for both is worse" holds for D_M at 40 dB beyond seed variation. Elsewhere it is on the border
      (1.6–2.5 seed SDs, depending on σ).
  - The diffusion priors were not repeated, so the B⁺ side of Q2 and QX2 and every QX3 / Q3 verdict rest on one seed.
- **S1: the yardstick.** Single-seed differences between regressors within about 2 σ (13 % on the flowers, 7 % on
  HSI-Drive) are not read as design effects. Statements of earlier notes that fall inside it:
  - Phase 3d §1 and §3: Q2 F and the SNR-averaged flower loss. Q1's F 40 dB cell is outside it.
  - Phase 3d §9: "both parts large and clearly positive" on the flowers; the V 60 dB control gain; "the mixing part is
    larger than the diffusion prior's joint loss" on the flowers (now 2.6 % against 2.3 %, about equal); the post hoc
    "Q2 if only X" on the flowers (−0.002 ± 0.012 on two seeds).
  - Phase 3e: QX2 F, "D_X is no better than D_M on the flowers", and D_X against D_F|P. QX1's F cells are inside it,
    except F 20 dB with the pooled σ_F.
  - Phase 3c (noisy down-sampling) compared single-seed regressors as well. Its differences (DT 24–38 % below B⁺) are
    far larger than this σ, but were not re-examined.
- **Outside the yardstick, and so robust:**
  - On HSI-Drive: D_X's gain over D_M (0.857 and 0.861), the joint regressors' loss against the specialist, and Q2.
    QX2 is outside only narrowly.
  - The S2 C and X parts on HSI-Drive (C +0.189, X +0.109; 5.9 σ and 3.4 σ), but not which is larger.
  - On the flowers: Phase 3d's Q1 cell at 40 dB.

## 7. Checks

Run on 2026-12-19 as three independent read-only checks (CPU, separate code), each followed by an adversarial re-check.

- **Numbers.** Every number of the report (1,151 values: S1 cells and σ, the D_F split, S2 points, the widened
  intervals, all 16 seed combinations, S3 at two seeds and at seed 42, the prediction flags) was recomputed by separate
  code that pairs cubes by file name. Everything agrees to 1e-9, and the bootstrap reproduces exactly. Seed 42 equals
  the Phase 3d, centre-control and Phase 3e reports. The delta-method formula was derived and checked. It is the right
  first-order SD, but on the flowers its approximation fails (§3).
- **Integrity.**
  - L of all 45 new records equals L of the seed-42 records cube by cube (largest difference 0), with the same cubes and
    noise.
  - Each of the 13 runs names one checkpoint, and all 13 checkpoints are distinct. Their sha256 match the files on disk.
  - Each evaluated epoch is its run's lowest monitoring loss.
- **Provenance.**
  - The spec was committed at 04:41:16 UTC. The seed-43 runs were launched at 04:42 and the rerun at 10:26. The records
    were written 10:29–16:00.
  - For the five machine-local pairs, the arguments equal the seed-42 run's in full except seed, save directory and
    device.
  - D_F seed 43 and the rerun differ from D_F's seed-42 run in the directory part of four paths (data root, prior,
    sensor config, split file). The content checked is the same: prior sha 1ad9108f…, config sha d62dea69…, the same
    counts of training and monitoring cubes (9,000 / 800), and L identical. The files on the other machine could not be
    hashed. The old run also lacks four arguments added later, all empty in the new runs.
  - All seven runs: DONE = 100, no STOPPED file, one launch each, no skipped or non-finite step.
  - The frozen export equals `git archive 3376cf7`. All 45 jobs and the report exited 0, and nothing was overwritten.
- **Training code of the seed-42 twins.** All six seed-42 twins were trained at earlier commits: 27a0e15 for D_V and D_M,
  18ae9bf for D_F|P and D_V|P, 948c9cd for D_X. The spec's "the only one at an earlier commit" is imprecise.
  - For D_V, D_M, D_F|P and D_V|P, the training-code difference to 3376cf7 is only the mixture-prior branch, which they do
    not take.
  - For D_X there is none.
  - Only D_F's pair differs in machine and in training code that applies to it (c878fde).
- **My launch mistake.** A one-second race in my launch script let D_V|P seed 43 start on GPU 3 next to D_X seed 43,
  instead of waiting for a free GPU. The two shared the GPU for D_V|P's whole training (04:42–10:28).
  - Effect: no skipped or non-finite steps, and the epoch times match an unshared run's. D_X shared the GPU for its
    epochs 1–50.
  - A second mistake: the waiter's log (`logs_p3cd/launch_later.log`) was truncated by a `tee /dev/stderr` and lost the
    D_V|P launch line. The launch is recorded in the run directory. The waiter also started the rerun at 10:26 on GPU 5.

## 8. Limits

- **Few seeds.** Two seeds per network, so σ is a rough estimate (see its range in §1).
- **The S2 seed adjustment is a simplification.** It treats a seed as a uniform shift of a network's mean, uses the
  domain's pooled σ, and is a first-order approximation that fails on the flowers.
- **Not repeated:** the diffusion priors.
- **The D_F recipe.** Its seed-42 run (other machine and commit) and its rerun here are the only same-seed pair; their
  difference mixes machine, code and run-to-run noise.
- **σ_F contains D_F's machine part.** The flower σ used in S2 (pre-registered) includes D_F's seed-43 / seed-42 value,
  and so its machine and commit part. Without it σ_F is 0.049–0.051, and §4 gives the range.

## 9. Provenance

- **Runs** (`runs/`, not in git), with the evaluated epoch (lowest monitoring loss):
  - `regress_fam_l1_s43_b64` (D_F, epoch 93)
  - `regress_fam_l1_drive_s43_b64` (D_V, 85)
  - `regress_fam_l1_flowerdrive_s43_b64` (D_M, 98)
  - `regress_fam_l1_flower_pooledprior_s43_b64` (D_F|P, 100)
  - `regress_fam_l1_drive_pooledprior_s43_b64` (D_V|P, 100)
  - `regress_fam_l1_flowerdrive_mixprior_s43_b64` (D_X, 88)
  - `regress_fam_l1_flower_rerun_b64` (D_F rerun, seed 42, 98)

  All were trained from a frozen export of 3376cf7 on 2026-12-19.
- **Records:** `sensor/eval/p3s_{F,V,M,PF,PV,X,Fr}_on_{F,V}_{setting}_main.json` (45 files, methods L and D), evaluated
  from the same export. Argument checks are in `args_checks/` (not in git).
- **Training curves:** wandb project `Diffu_HSI`, group `phase3s_seed_repeat` (mirrored from the logs after training).


## Addendum of 2026-12-20: six seeds on the flowers

`2026-12-19-flower-seeds-RESULTS.md` trained four more seeds (44–47) of the four flower regressors. Spec b295074, k = 6 by
ruling 2.

**Flower statements of this note that it qualifies:**
- **Q1's 40 dB cell.** §1 item 5, §6 and "Outside the yardstick, and so robust" put it beyond seed variation. At six seeds it is "undecided": 1.092 [0.954, 1.250].
- **The flower Q2 and QX2.** Both "point the same way at both seeds", but at six seeds their point values are about 0: +0.013 and +0.007.
- **D_F's seed SD.** It is 0.106 over six runs, against the 0.059 from one pair. Two of the four new D_F runs train much worse, with no systematic cause found.

**What stands:** this note's HSI-Drive statements, and the yardstick itself.
