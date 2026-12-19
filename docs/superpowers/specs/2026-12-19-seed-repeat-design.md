# Seed repeat of the six sensor regressors of Phases 3d and 3e

Written and committed before any network of this repeat was trained and before any result of the mixture-prior regressor D_X (spec
2026-12-19 mixture-prior-regressor) on a test cube existed.

## 1. Why

Every sensor regressor of Phases 3, 3d and 3e was trained once (seed 42). The centre control's verdict (spec 2026-12-17 two-dataset, §8;
"mostly the centre", share 0.59 on flowers and 0.54 on HSI-Drive) holds by 0.05 % of the control's error, far below the only seed
variation on record (another task's regressor: 1.6 % and 0.4 % on the same 50 test cubes). So which part of the joint regressor's loss is
larger is not established, and the size of the other Phase 3d / 3e differences against seed variation is unknown. The user asked on
2026-12-19 for both the mixture-prior regressor and, after it, this repeat.

## 2. Networks

A second run, seed 43, of each regressor, with everything else as its seed-42 run (data, prior and config, loss, batch, learning rate,
epochs, checkpoint with the lowest monitoring loss):

| Name | Seed-42 run | Seed-43 run | Prior / config | Training files |
|---|---|---|---|---|
| D_F | `regress_fam_b64` (epoch 85; earlier commit, other machine) | `regress_fam_l1_s43_b64` | R1 / `config.json` | the Phase 3 loader's |
| D_V | `regress_fam_l1_drive_b64` | `regress_fam_l1_drive_s43_b64` | drive / `config_drive.json` | `lists_drive.json` |
| D_M | `regress_fam_l1_flowerdrive_b64` | `regress_fam_l1_flowerdrive_s43_b64` | pooled / `config_flower_drive.json` | `lists_flower_drive.json` |
| D_F\|P | `regress_fam_l1_flower_pooledprior_b64` | `regress_fam_l1_flower_pooledprior_s43_b64` | pooled | the Phase 3 loader's |
| D_V\|P | `regress_fam_l1_drive_pooledprior_b64` | `regress_fam_l1_drive_pooledprior_s43_b64` | pooled | `lists_drive.json` |
| D_X | `regress_fam_l1_flowerdrive_mixprior_b64` | `regress_fam_l1_flowerdrive_mixprior_s43_b64` | mixture / `config_flower_drive_mix.json` | `lists_flower_drive.json` |

Plus **D_F's seed-42 recipe retrained on this machine** (`regress_fam_l1_flower_rerun_b64`, seed 42): D_F's seed-42 run is the only one
trained at an earlier commit on another machine, so D_F's seed-43 run differs from it by machine and code as well as by seed. The rerun
separates the two (S1).

Each run is started with `scripts/pilot/launch_run.sh` from a frozen export of the commit that holds this spec, and its `args.json` must
equal its seed-42 run's in every argument except seed, save_dir and device (paths compared by their last component); the evaluation
queue checks this (`scripts/sensor/check_run_args.py`) and that the run finished its schedule (DONE holds 100, no STOPPED file) before
any record. A crashed run is resumed with the launcher; a run that cannot finish, or fails the check, is recorded as a ruling and nothing
is concluded without it. If a Phase 3e ruling changes D_X's training, D_X's seed-43 run is retrained under a new name.

The seed sets the network's initial weights and the order of the training cubes. The measurement noise of a cube in an epoch is fixed
by the sensor config's seed and is the same for every run. About 48 GPU-hours in all.

## 3. Evaluation

Each new network on its domain(s), the 50 F test cubes and 50 V test patches, the five settings and the same noise as the seed-42
records: records `p3s_{F,V,M,PF,PV,X}_on_{F,V}_{setting}_main` and `p3s_Fr_on_F_{setting}_main` (methods L and D; 45 records). Integrity
check: L of each new record equals L of the seed-42 record of the same prior and domain, cube by cube (within 1e-4 % of the range); the
records of one run all name one checkpoint, and seed 42 and seed 43 name different ones. If a check fails, nothing is concluded until the
cause is recorded as a ruling, and a re-evaluation uses new record names. No diffusion model is run again; B+ records are Phase 3d's.
The report waits for D_X's seed-42 records and for the Phase 3e report (whose integrity check covers them).

With rho(a, b) the per-cube log(RMSE_a / RMSE_b) and clustered SEs as in Phase 3d:

- **S1, seed variation.** Per network and domain: rho(seed 43, seed 42), per setting and averaged per cube over the four device-1 SNRs
  (d, its mean), with its clustered SE. The seed SD of a network's mean log RMSE is estimated as sigma = sqrt(mean of d^2 / 2): pooled
  over the 8 network-domain values (they come from 6 training pairs; D_M's and D_X's two domains share a pair), per domain over its 4
  independent pairs (F: D_F, D_M, D_F|P, D_X; V: D_V, D_M, D_V|P, D_X), and without D_F. For D_F, the rerun gives rho(rerun, seed-42 run)
  (machine and code, plus rerun variation) and rho(seed 43, rerun) (seed alone, on this machine). Reported.
- **S2, the centre control on two seeds (the main question).** Each network's per-cube log RMSE is averaged over its two seeds (the
  geometric mean of the two RMSEs; D_F's are its seed-42 and seed-43 runs, not the rerun). C, X, T and share = mean C / mean T over the
  four device-1 SNRs are formed as in the two-dataset spec §8.3, with the same cluster bootstrap (10,000 resamples, seed 0). The
  bootstrap covers the cubes only, so each side of its 95 % interval is widened by the seed variation of the seed-averaged share:
  half-width' = sqrt(half-width^2 + (1.96 sd)^2), sd = sigma_domain * sqrt((1 + share^2 + (1 - share)^2) / 2) / mean T (delta method;
  each network's seed-averaged mean has seed variance sigma^2 / 2), sigma_domain from S1 (F including D_F). The §8.3 rule is applied to
  this interval: centre if it lies above 0.5, mixing if below, otherwise both. Also reported: the bootstrap-only verdict, C, X and T per
  setting, and the point share for each of the 8 choices of one seed per network (specialist, control, joint). **Which part is larger
  counts as settled** only if the verdict is "centre" or "mixing" and all 8 point shares lie on the same side of 0.5; otherwise it is
  stated as not settled.
- **S3, the earlier verdicts on two seeds.** Phase 3d's Q1 and Q2 and Phase 3e's QX1 and QX2 are recomputed with the seed-averaged
  regressors (B+ unchanged). They are reported next to the single-seed verdicts, which stand as taken.

The report `sensor/report__p3s_seed_repeat.json` is written once (`scripts/sensor/compare_seed_repeat.py`; queue
`scripts/sensor/queue_seed_repeat.py`).

## 4. Predictions

1. Seed variation is small against the effects of Phase 3d: for every network and domain, |d| <= 0.02 (two seeds within 2 % of each
   other, averaged over the device-1 SNRs), and the pooled sigma <= 0.01. Graded with and without D_F.
2. S2: the seed-averaged share stays between 0.45 and 0.65 on both domains, and which part is larger is not settled on at least one
   domain.
3. S3: QX1's answer (no / undecided / yes) and both QX2 verdicts are the same on two seeds as on seed 42. (Phase 3d's Q2 staying
   "diffusion gains" is expected by construction, its margin being 8-15 times the expected seed SD; it is reported, not graded.)

Predictions 1-3 are graded in the report (`prediction_1` to `prediction_3`).

## 5. What the outcomes mean

- The verdict of the two-dataset spec §8 ("centre", seed 42) stands as taken; S2 is the pre-registered two-seed answer to the question it
  left open. **Settled, centre:** the pooled Gaussian prior is the larger part of the joint regressor's loss, beyond seed variation; the
  §8.4 consequence holds as written. **Settled, mixing:** the mixing is the larger part; Phase 3d's result is mostly a property of one
  network covering two domains. **Not settled:** the two parts are of comparable size at the precision two seeds give; the results are
  read as "both, about half each", and no further seeds are planned unless the user asks.
- S1 gives the yardstick for every Phase 3d / 3e difference between regressors: differences within about 2 sigma of a network's seed
  variation are not read as effects of the design.
- S3: where a two-seed verdict differs from the single-seed one, the single-seed verdict is cited as taken and marked as not robust to
  the regressor's seed.

## 6. Limits known in advance

Two seeds give one degree of freedom per network; sigma is a rough estimate (4 values per domain). The seed adjustment in S2 assumes the
seed effect is a shift of a network's mean log RMSE, the same for every cube, and uses the domain's pooled sigma, not each network's. The
diffusion priors are not repeated. The rerun is the only check of the other-machine D_F; the other specialists' seed-42 runs are on this
machine.

## 7. Rulings

None yet.
