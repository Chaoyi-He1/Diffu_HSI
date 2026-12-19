# Four seeds of the regressors scored on the flower cubes

Written and committed before any network of it is trained.

## 1. Why

The seed repeat (spec and results note 2026-12-19 seed-repeat) found that single runs of the sensor regressors differ by 1.4–14 % on
the same test cubes. The seed SD of a network's mean log RMSE is 0.063 on the flowers (F) and 0.032 on HSI-Drive (V). By that spec's
yardstick (differences within about 2 σ are not read as design effects), applied post hoc, the HSI-Drive results stand beyond seed
variation. On the flowers they do not:
- the move towards diffusion when the data widen (Phase 3d Q2, Phase 3e QX2) has combined z 1.2–1.95;
- the joint regressors' loss against the flower specialist is on the border (1.6–2.5 σ).

The user asked on 2026-12-19 for more seeds of the flower regressors, to settle the flower question.

## 2. Networks

Two more seeds, 44 and 45, of each of the four regressors that are scored on the flower cubes:

| Name | Runs, seeds 44 and 45 | Reference run (seed 43) | Prior / config | Training files |
|---|---|---|---|---|
| D_F | `regress_fam_l1_s{44,45}_b64` | `regress_fam_l1_s43_b64` | R1 / `config.json` | the Phase 3 loader's |
| D_F\|P | `regress_fam_l1_flower_pooledprior_s{44,45}_b64` | `regress_fam_l1_flower_pooledprior_s43_b64` | pooled / `config_flower_drive.json` | the Phase 3 loader's |
| D_M | `regress_fam_l1_flowerdrive_s{44,45}_b64` | `regress_fam_l1_flowerdrive_s43_b64` | pooled | `lists_flower_drive.json` |
| D_X | `regress_fam_l1_flowerdrive_mixprior_s{44,45}_b64` | `regress_fam_l1_flowerdrive_mixprior_s43_b64` | mixture / `config_flower_drive_mix.json` | `lists_flower_drive.json` |

**Optional extension.** Seeds 46 and 47 of the same four networks are run only if the user asks for them before the first
seed-44 / seed-45 record exists, so that the decision cannot depend on the results. In that case k = 6 replaces k = 4 everywhere
below, and the report waits for all twelve runs. Otherwise k = 4.

**How the runs are made.**
- Each run's `args.json` must equal its reference run's in every argument except seed, save_dir and device. Paths are compared by
  their last component, and the queue checks this.
- The queue also checks that the run finished its schedule: DONE holds 100 and there is no STOPPED file.
- Each run is started with `scripts/pilot/launch_run.sh` from a frozen export of the commit that holds this spec. The GPUs are fixed in
  advance, so no two runs share one:
  - GPU 2: D_M s44; GPU 3: D_M s45; GPU 4: D_X s44; GPU 5: D_X s45;
  - GPU 6: D_F s44, then D_F|P s44; GPU 7: D_F s45, then D_F|P s45.
- The second run on GPUs 6 and 7 starts only when the first run's DONE exists and its GPU has no process. It is launched on that GPU
  only: it retries while the GPU is busy and never falls back to another GPU.
- After each launch, the GPU must show exactly one compute process. Each run's arguments are checked against its reference run right
  away (`check_run_args.py` without `--require_done`), so a wrong argument shows within minutes, not after training.
- The evaluation queue is started only after all runs have DONE, so it cannot take a GPU that a training is about to use.
- A crashed run is resumed with the launcher. If a run cannot finish, its replicate (its seed, for all four networks) is dropped, k
  falls by one, and this is recorded as a ruling.
- The cost is about 67 GPU-hours, about 12 hours of wall clock. No diffusion prior is trained.

**The four replicates.** The seed sets the initial weights (the same for the same seed, since the four networks share the
architecture) and the order of the training cubes. The measurement noise is the same in every run. The runs are not bit-reproducible
(bf16, no deterministic flag).
- **Primary set:** for each network, its runs with seeds 42, 43, 44 and 45 on this machine. For D_F, seed 42 is the rerun
  `regress_fam_l1_flower_rerun_b64`.
  - Reason: the original seed-42 run was trained at another commit (c878fde) on another machine. Every other run was trained on
    this machine: the seed-42 runs of D_M, D_F|P and D_X at 27a0e15, 18ae9bf and 948c9cd, whose training code for these networks is
    the same as now (seed-repeat note §7).
  - Disclosure: this choice was made after the test results of both D_F seed-42 runs had been seen. It reverses the seed repeat,
    which used the original run. The "settled" rule below guards against the choice deciding a verdict.
- **Sensitivity set:** the same, with D_F's original seed-42 run (`regress_fam_b64`) in place of the rerun.

## 3. Evaluation

**Records.**
- Each new network is evaluated on the 50 F test cubes at the five settings of Phase 3d, with the same noise. D_M and D_X are also
  evaluated on the 50 V test patches (reported only).
- Records: `p3f_{net}_s{44,45}_on_{dom}_{setting}_main`, methods L and D. F and PF are scored on F only, M and X on F and V: 60
  records.
- The checkpoint is the one with the lowest monitoring loss. The seed-42 and seed-43 records are those of Phases 3, 3d and 3e and of
  the seed repeat. B⁺ (one run each) comes from two places: B⁺_F is Phase 3's `e1_dev1_seq_*_Bp`, B⁺_M is Phase 3d's.
- Integrity: L of every new record equals L of the seed-42 record of the same prior and domain, cube by cube (within 1e-4 % of the
  range). Each run's records name one checkpoint, and all runs' checkpoints differ. If a check fails, nothing is concluded until the
  cause is recorded as a ruling.

**Statistics.**
- Replicates are paired by seed: replicate s is the four networks' runs with seed s.
- For a contrast of networks, d_{s,i} is the per-cube log RMSE contrast of replicate s on cube i, averaged over the four device-1
  SNRs (or taken at one SNR, for a cell). Then:
  - c_s = mean over cubes of d_{s,i}; the estimate r = mean over s of c_s;
  - SE_seed = SD(c_s) / sqrt(k), with k = 4 and k − 1 degrees of freedom;
  - SE_cube = the clustered SE (`scripts/paired_stats.py`; clusters are source images) of the per-cube mean over s of d_{s,i}, with
    G − 1 degrees of freedom;
  - SE = sqrt(SE_seed² + SE_cube²), with degrees of freedom by Welch–Satterthwaite;
  - the 95 % interval is r ± t(0.975, df) · SE.
- Notation: D_a is network a's per-cube log RMSE, so a contrast such as D_M − D_F is a per-cube log ratio. Every contrast is
  averaged as above. The contrasts are:

- **F1, the joint regressors' loss on the flowers.** T = D_M − D_F and X1 = D_X − D_F, SNR-averaged. "Established" if the
  interval's lower end is above 0.
- **F2, Q1 and QX1 on the flowers, per device-1 cell.**
  - The rule is the same 5 % tolerance as before, now on this interval: "yes" if the upper end ≤ log 1.05, "no" if the lower end >
    log 1.05, otherwise "undecided".
  - The answer for the flowers is "no" if any of the four cells is "no", "yes" if all are "yes", otherwise "undecided".
- **F3, the main question: does widening favour diffusion on the flowers?**
  - Q2 = (B⁺_M − B⁺_F) − (D_M − D_F) and QX2 = (B⁺_M − B⁺_F) − (D_X − D_F), SNR-averaged, with B⁺_a the per-cube log RMSE of
    diffusion prior a.
  - "Diffusion gains" if the upper end is below 0, "regression gains" if the lower end is above 0, otherwise "no detectable change".
  - The B⁺ terms are fixed (one run each), so these intervals cover only the regressors' seed variation and the cube sampling.
  - Reported with each: σ_B*, the seed SD per diffusion run at which the interval would reach 0. It is
    σ_B* = sqrt(((|r| / t)² − SE²) / 2), for two independent B⁺ runs, and "0" if the interval already contains 0.
- **F4, the split of the joint regressor's loss.** S = C − X = 2 D_F|P − D_F − D_M, SNR-averaged.
  - "Centre" if the lower end is above 0, "mixing" if the upper end is below 0, otherwise "both".
  - "Centre" or "mixing" counts only if T is established in the same set. Otherwise the verdict is "both (T not established)".
    S > 0 is equivalent to the centre share C / T > 1/2 only when T > 0; if T's interval contains 0, the share's interval is
    unbounded.
  - The share is reported without an interval: a ratio with a denominator this uncertain has none worth quoting (seed-repeat note
    §3).

**Settled.** A flower verdict of F1–F4 counts as settled only if the primary set and the sensitivity set give the same verdict.
For F2 the answers are compared, not single cells. Otherwise the verdict is stated as depending on which seed-42 run of D_F is
used.

**Reported, not judged:**
- log(D_X / D_M) on the flowers;
- each network's seed SD of its SNR-averaged mean log RMSE over its four runs (for D_F, also over all five);
- F1–F4 with two seeds only (42 and 43, same method; in both sets, so the primary two-seed numbers use the rerun and differ from
  the seed repeat's published ones), to show what the extra seeds changed;
- F1–F4 with df = k − 1 in place of Welch–Satterthwaite, a more conservative check (§6);
- D_M and D_X on V: their seed SDs and log(D_X / D_M). V's specialists have only two seeds, so no V verdict is taken.

The report `sensor/report__p3f_flower_seeds.json` is written once by `scripts/sensor/compare_flower_seeds.py`, run by the queue
`scripts/sensor/queue_flower_seeds.py`. Its code is committed before the first record.

## 4. Predictions

These come from projecting the two seeds to four by the rule of §3. The seed SD of each contrast is taken from its 42 / 43 pair, so it
has one degree of freedom, and the projections are rough. Each prediction is a statement about named report fields.

1. F1 (primary set): T and X1 both established. Projected intervals: T [+0.032, +0.116], X1 [+0.023, +0.172].
2. F2 (primary set): Q1's flower answer is "no", and the 40 dB cell is the only "no" cell. QX1's flower answer is "undecided".
3. F3 (primary set): Q2 and QX2 both "diffusion gains". QX2 is a coin flip: its projected upper end is −0.002.
4. F4 (primary set): "both".
5. Settled:
   - Q1's flower answer is settled;
   - X1 is not settled (projected sensitivity interval [−0.008, +0.250]);
   - Q2 is not settled (projected sensitivity interval [−0.167, +0.018]).

   T's settling is a knife-edge (projected sensitivity lower end +0.002) and is not predicted.
6. Seed SDs on the flowers (primary set): both flower-only networks (D_F, D_F|P) vary more between seeds than both joint ones (D_M,
   D_X). The two-run values are 0.059, 0.078, 0.031 and 0.010.

The report grades each prediction.

## 5. What the outcomes mean

- **F3 settled "diffusion gains" for both Q2 and QX2:**
  - On the flowers too, the move towards diffusion stands beyond the regressors' seed variation, conditional on one run per diffusion
    prior. "Widening favours diffusion" then holds on both datasets, for the pooled-prior and the mixture-prior joint regressor.
  - The diffusion priors' seed variation is unmeasured. σ_B* says how small it would have to be. In the projection it is only about
    0.005–0.008, below the regressors' 0.01–0.08, so this reading is fragile, and the note will say so.
- **F3 "no detectable change", or not settled:**
  - At four seeds, widening the data does not detectably favour diffusion on the flowers. The seed-42 flower verdicts of Phases 3d
    and 3e were within the regressors' seed variation, and the main answer stands for HSI-Drive only.
  - The report then gives, for Q2 and QX2 in each set and as the maximum over the two sets, the number of seeds the measured SDs
    would need. That is the smallest k ≥ 4 with t(0.975, df_k) · sqrt(SE_cube² + SD(c_s)² / k) ≤ |r|, where df_k uses k − 1 for the
    seed part.
    - It is "none" if even infinitely many seeds would not do, i.e. t(0.975, G − 1) · SE_cube ≥ |r|.
    - It is "> 200" if the k is finite but above 200.
    - It is the k at which the expected interval just reaches 0. By simulation, the chance of a conclusive answer at that k is only
      about 0.6–0.7.
  - Adding seeds after seeing these results is a second look and raises the rate of false verdicts. A further extension would be a
    new pre-registration, and its report would say so. Whether to run it is the user's decision.
- **F3 "regression gains":** on the flowers the widening favours the regressor. The direction of Phase 3d's flower result would be
  reversed.
- **F1 established and settled:** one regressor for both datasets is worse than the flower specialist, beyond seed variation.
  Otherwise that statement is not established on the flowers.
- **F4:**
  - "Centre" or "mixing", if settled, answers Phase 3d's open question for the flowers.
  - "Both" leaves it open. The pre-registered reading stays "both, about half each".

## 6. Limits known in advance

- Four replicates give 3 degrees of freedom for the seed part. The t quantile is large, so intervals are wide.
- The interval is slightly anti-conservative. A simulation (k = 4, normal two-way random effects, seed×cube SD as in the data) gives
  93.7–94.3 % coverage. A heavy-tailed seed effect in one direction lowers it to about 93 %. The df = k − 1 version is reported as a
  check; it covers 97–99.9 %.
- The projection says Q2, the main question, will probably not settle at four seeds (the sensitivity set needs about six). That is
  why the optional extension exists.
- Pairing by seed is a design choice. It helps only if networks with the same seed share part of their run-to-run variation.
- The diffusion priors are not repeated, so every B⁺ term is one run.
- The primary set's D_F seed 42 is a rerun of a run made elsewhere, and the sensitivity set covers the other choice.
- Two datasets, one network size, 100 epochs, as before.

## 7. Rulings

1. **(2026-12-19, before any training finished and before any p3f record.) F4's verdict field and the code review.**
   - **F4.** F4's verdict is one of "centre", "mixing" or "both". When S's interval excludes 0 but T is not established, the
     verdict is "both", and the report keeps the qualifier in separate fields: the verdict S alone would give, and whether T is
     established. "Settled" and prediction 4 compare the verdict field. This replaces the label "both (T not established)" of §3,
     which would have made two "both" verdicts count as different.
   - **Code review.** The review also led to two code changes:
     - the report keeps the intervals of the df = k − 1 check, not only its verdicts;
     - the "seeds needed" search starts at the number of seeds in use (6 with the extension);
     - a NaN in L, D or B⁺ now fails the integrity check (it used to pass the L comparison silently).
2. **(2026-12-19, 18:54 UTC: the extension is taken, k = 6.)** The user asked for seeds 46 and 47 ("做吧", in reply to the question
   whether to add them). At that time the seed-44 / seed-45 runs were still training and no p3f record existed. So k = 6 applies
   everywhere, and the report waits for all sixteen runs.
   - **GPU plan.** The extension's eight runs take the GPUs as the first eight free them, each on a fixed GPU:
     - GPUs 2–5: D_M s46, D_M s47, D_X s46, D_X s47, each after the seed-44 / seed-45 run of the same network on that GPU;
     - GPUs 6 and 7: D_F s46 then D_F|P s46, and D_F s47 then D_F|P s47, after D_F|P s44 / s45.
   - **Cost and timing.** About 67 more GPU-hours. The last runs end about 23 hours after the first launch.
   - **Queue.** The evaluation queue (`--new_seeds 44 45 46 47`) starts only after all sixteen runs have DONE.
