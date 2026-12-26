# Phase 6, one model for three datasets: Results

**Spec:** `docs/superpowers/specs/2026-12-23-one-model-three-datasets-design.md` with rulings 1-12.
**State:** done. 34 new trainings, 54 frozen networks, one scoring run, one report, five independent checks (section 7).
**Data source:** the oral patches are made from ODSI-DB (Hyttinen et al., Applied Sciences 10(20):7246, 2020; Zenodo 13980878), licence CC BY-NC-SA 4.0. Only numbers over all patches are given here; lists and per-patch records stay on disk.

**Result in short.** The user's expectation, that one diffusion model copes better with several datasets than one regressor, is **not met**. Unless said otherwise: mean of four noise levels on the training sensor, RMSE ratio with 95 % interval.

- **As the single model for three datasets (main version S: one network, small tables per dataset) neither method is established as better:** diffusion over regression 1.002 [0.993, 1.012]. Diffusion is better on flowers (0.988), undecided on HSI-Drive and oral patches.
  In the strictest version, one of everything (P, reported, not judged), the regressor is 2 % better on the training sensor and diffusion 13 % better on the other sensor.
- **Joint training as done here moved the balance towards the regressor, by 1.7 %:** 1.018 [1.013, 1.022]. It is a small effect (inside 0.97-1.03) but a firm one, established on flowers and oral patches, not on HSI-Drive.
- **The number of datasets is not shown to be the cause.** A joint network also takes three times the steps of a specialist, and on flowers and HSI-Drive together longer training alone gives a shift of the same size. Oral patches, with the largest shift, have no such control.
- **What diffusion keeps:** separate models on flowers (3 % better) and on oral patches (2 % better); and the other sensor (device 2, at 30 dB only, reported, not judged): on the mean 7 % better as one model, 8.5 % with separate models. That lead is not established on HSI-Drive, and the regressor was trained for the first sensor only.

## 1. What was compared

B is the diffusion prior centred on W (B_W of Phase 5), D the strongest regressor from W (D_WA with its additions). "1": a specialist per dataset, picked by the reading ("the switch"). "S": one 59 M network for all three datasets with a small set of tables and a 3 M cube-mean part per dataset. "P": one of everything. "L": specialist with 300 instead of 100 epochs.
Flowers: 152 patches of 76 classes; HSI-Drive: 100 patches of 12 recording runs; oral: 150 patches of 13 inferred person groups, three folds over persons.

- 34 trainings; interrupted once for a server update (ruling 11). The networks were frozen (`sensor/p6_networks.json`, commit 9ebacb3) before the first test cube was scored.
- 649 records (592 scores, 25 picks, 32 for wrong picks), all from the export of 854c6b3 on 2026-12-26; 48 of 48 commands ended without an error. `sensor/report__p6_one_model.json`, taken once at 12:41 UTC.
- The reading chose the right dataset in every case but four, all of them the same HSI-Drive cube (20 dB in three folds, device 2 in one). With the true dataset every conclusion is the same.

## 2. Accuracy

RMSE in % of the range on the 64-band grid, geometric mean over cubes, runs and noise levels (arithmetic means are larger; no order between B and D changes).

| | flowers, mean of 4 SNRs | HSI-Drive | oral | flowers, device 2 | HSI-Drive | oral |
|---|---|---|---|---|---|---|
| W, no network | 1.290 | 1.259 | 0.485 | 1.854 | 1.618 | 0.750 |
| W_mix, no network | 1.258 | 1.138 | 0.456 | 1.743 | 1.451 | 0.692 |
| B, separate | **1.084** | 0.923 | **0.401** | **1.417** | 1.140 | **0.588** |
| D, separate | 1.121 | 0.915 | 0.410 | 1.631 | 1.171 | 0.650 |
| B, one network (S) | **1.099** | 0.940 | 0.399 | **1.432** | 1.160 | **0.587** |
| D, one network (S) | 1.112 | 0.926 | 0.398 | 1.623 | 1.185 | 0.637 |
| B, one of everything (P) | 1.145 | 0.983 | 0.463 | **1.491** | **1.203** | **0.663** |
| D, one of everything (P) | **1.125** | **0.948** | 0.461 | 1.699 | 1.339 | 0.785 |
| B, 300 epochs, one run | 1.067 | 0.900 | - | 1.395 | 1.115 | - |
| D, 300 epochs, one run | 1.095 | 0.874 | - | 1.607 | 1.131 | - |

Bold: better than the other method of the same version with a 95 % interval that excludes 1 (not marked for the single 300-epoch runs).

## 3. The two main statements (version S, device 1, mean of four SNRs)

| B over D | flowers | HSI-Drive | oral | mean of the three |
|---|---|---|---|---|
| separate models, B_1 / D_1 | 0.967 [0.960, 0.975] | 1.009 [0.984, 1.035] | 0.978 [0.971, 0.985] | 0.985 [0.976, 0.994] |
| **Q2: one model, B_S / D_S** | 0.988 [0.980, 0.996] | 1.015 [0.988, 1.042] | 1.004 [0.994, 1.013] | **1.002 [0.993, 1.012]**, p 0.66 |
| **Q1: the second row over the first** | 1.021 [1.015, 1.028] | 1.005 [0.997, 1.014] | 1.026 [1.018, 1.034] | **1.018 [1.013, 1.022]**, p < 0.001 |

| Joint over separate | flowers | HSI-Drive | oral | mean of the three |
|---|---|---|---|---|
| diffusion, B_S / B_1 | 1.014 [1.009, 1.018] | 1.018 [1.012, 1.024] | 0.995 [0.992, 0.999] | 1.009 [1.006, 1.012] |
| regressor, D_S / D_1 | 0.992 [0.988, 0.997] | 1.013 [1.005, 1.021] | 0.970 [0.963, 0.977] | 0.992 [0.987, 0.996] |

- **Q2, registered outcome: "not established".** This is not "equal".
- **Q1, registered outcome:** "having several datasets favours the regressor on the mean over the three datasets, by 1.7 %; it costs the diffusion model more", together with "changes the balance between the methods by less than 3 %". Both sentences are the ones fixed in the spec. Read alone they say too much, in two ways:
  - *They do not name the cause* (section 4).
  - *"Costs more" sounds as if both lost.* On flowers diffusion lost 1.4 % and the regressor gained 0.8 %; on HSI-Drive both lost (1.8 and 1.3 %); on oral patches both gained (0.5 and 3.0 %).
- **How firm Q1 is.** Above 1 in all six pairs of joint runs, all three folds, 75 of 76 flower classes, 10 of 12 recording runs and 13 of 13 persons; at every noise level, on device 2 and on the 31 bands (1.016 [1.011, 1.020]). No cluster, cube or run decides it. The three fold means alone give [1.010, 1.026].
- **On the 31 bands** two verdicts of the first table become undecided: Q2 on flowers, 0.992 [0.984, 1.000], and separate models on the mean, 0.993 [0.983, 1.003]. The 64-band grid decides, as registered. The lead of separate diffusion models on flowers (0.975) and on oral patches (0.985) holds on both.
- **By noise level.** On flowers the single diffusion model leads only at 30 and 20 dB (0.981, 0.966); at 60 dB the regressor is better (1.010 [1.004, 1.017]). On HSI-Drive the regressor is better at 30 dB, with one model (1.045 [1.010, 1.080]) and with separate ones (1.039 [1.005, 1.074]). At 60 dB separate diffusion models are better there (0.972 [0.948, 0.997]; undecided on the 31 bands); with one model this is not established (0.985 [0.960, 1.010]).

## 4. Several datasets, or more steps?

A joint network sees each dataset as often as a specialist and therefore takes three times as many steps (3,375 against 1,125 per epoch). The spec planned a control for this: specialists with 300 epochs, one run per method, on flowers and HSI-Drive.

| Towards the regressor if above 1 | flowers | HSI-Drive | mean of the two |
|---|---|---|---|
| Q1 | 1.021 [1.015, 1.028] | 1.005 [0.997, 1.014] | 1.013 [1.008, 1.019] |
| longer training alone (registered: seed 42 against seed 42) | 1.011 [0.998, 1.024] | 1.029 [1.005, 1.054] | 1.020 [1.007, 1.033] |
| the same against the mean of five specialists (post hoc) | 1.007 [0.997, 1.018] | 1.020 [1.001, 1.039] | 1.013 [1.003, 1.024] |
| joint against 300-epoch specialists, (B_S / B_L) / (D_S / D_L) (post hoc) | 1.014 [1.004, 1.025] | 0.986 [0.969, 1.003] | 1.000 [0.990, 1.010] |

- **What can be said:** at equal passes over each dataset Q1 holds. On the mean of flowers and HSI-Drive longer training alone gives a shift of the same size, and against specialists with as many steps no difference between the methods was found. Both methods are then 3.7 % *worse* as one model than as separate ones.
- **What cannot be said:** that several datasets as such favour the regressor; nor that longer training explains Q1. The 1.000 is the mean of two rows that point in opposite directions, from one long run per method and dataset. By noise level it changes sign too: 1.016 at 60 dB and 1.012 at 40 dB towards the regressor, 0.975 [0.960, 0.989] at 20 dB towards diffusion (post hoc). The 300-epoch specialist also sees its own patches three times as often, so neither baseline separates the two causes.
- **Oral patches have the largest Q1 and no control.** Their specialists would have to be trained for 300 epochs to make the same comparison.

## 5. Version P, the switch, networks of another dataset

- **One of everything (P)** is worse than the switch for both methods: B 1.091 [1.079, 1.103], D 1.054 [1.040, 1.068], on oral patches 16 and 12 %. The regressor loses less (Q1-P 1.036 [1.023, 1.049]); this is the cost of one network and one set of statistics together. It is also the more accurate one on the mean (Q2-P 1.020 [1.006, 1.034]; with separate models B_1 / D_1 is 0.985 [0.976, 0.994]). On device 2 both are reversed (section 6).
- **One network against the switch (Q3):** B_S 1.009 [1.006, 1.012], D_S 0.992 [0.987, 0.996]; both at most 5 % worse on every dataset, at 68 M instead of 186 M weights. Against specialists of the same number of steps the price is 3.7 % for both methods on the mean of flowers and HSI-Drive (post hoc, one long run each; not known for oral patches).
- **Networks of another dataset** (30 dB) are 2.4 to 10.4 times worse than the right specialist for both methods. In three of the six pairs the diffusion model is the worse one, by 4 to 8 %; in the other three no difference is established. A specialist cannot be used on another dataset.
- **Uncertainty:** the 90 % intervals of B cover 88.7 to 90.8 % for the single model S (mean over cubes, every setting), 85 to 99 % for P. W has this too (87.8 to 91.4 %). The CRPS of B_S is lower than that of W_mix (0.591 against 0.679 on flowers). The regressor gives no uncertainty.
- **Against no network at all** (W_mix) each single model has a 14 % lower RMSE on device 1; a difference between the two is not established (post hoc).

## 6. The other sensor (device 2, 30 dB): reported, not judged

| B over D | flowers | HSI-Drive | oral | mean of the three |
|---|---|---|---|---|
| separate models | 0.869 [0.856, 0.882] | 0.973 [0.931, 1.017] | 0.905 [0.894, 0.917] | 0.915 [0.901, 0.929] |
| one model (S) | 0.882 [0.868, 0.896] | 0.979 [0.935, 1.025] | 0.921 [0.907, 0.935] | 0.926 [0.911, 0.942] |
| one of everything (P) | 0.878 [0.858, 0.898] | 0.898 [0.842, 0.958] | 0.845 [0.826, 0.864] | 0.873 [0.853, 0.894] |
| Q1, version S | 1.015 [1.006, 1.024] | 1.006 [0.996, 1.015] | 1.017 [1.007, 1.028] | 1.013 [1.008, 1.018] |
| Q1, version P | 1.010 [0.995, 1.025] | 0.923 [0.890, 0.957] | 0.933 [0.912, 0.955] | 0.955 [0.941, 0.969] |

- The networks were trained once and the sensor was replaced; its response is known to W and to the sampler of B. The error of the single diffusion model grew by 12 %, that of the single regressor by 22 %.
- **In version S the lead does not come from the joint training:** Q1 is above 1 here too, and at 30 dB on device 1 there is no established lead on the mean (1.009 [0.997, 1.022]). It comes with the change of sensor.
- **In version P it is different:** there the regressor loses more by going to one of everything (Q1-P 0.955), on HSI-Drive and oral patches. This is the one place where the numbers point the way the user expected. It mixes one network with one set of statistics, at one setting, against a regressor that never saw this sensor, and is reported only.
- **Limits.** One other sensor, one noise level. The diffusion model is not trained for a sensor, the regressor was trained on device 1 only. A regressor trained on many sensors was not part of this phase; in Phase 5 it narrowed the gap on flowers and device 2 from 13 to 10 %. Device 2 was one of the settings on which the design of B was chosen. On HSI-Drive the lead is not established for S and for separate models.

## 7. Five independent checks, and what they correct

Each worked from the records, lists and checkpoints with its own code; two more tried to refute their findings. Scripts and output: `Diffu_results/logs_p6/check/` (disk only). **No main number changed.**

- **Statistics:** recomputed from section 6 of the spec without the report's code; estimates, intervals, p values agree to rounding, and a bootstrap that resamples clusters and runs gives the same intervals.
- **Scores:** 11 test cubes, two noise levels, 16 of the 54 networks recomputed on a GPU with own readings, W and metric: 88 scores agree to 7e-5 (relative). All 131 frozen files have their sha256. No test cube is on a list of a network scored on it. The networks and the sampler themselves were run, not reprogrammed.
- **A search for a mistake on either side** found none. The joint trainer gives the specialist trainer's items and loss exactly; lists, floors, turns and cube-mean parts are the same for D_S and D_1; the losses on the monitoring cubes already show Q1 (1.015).

What they correct in the report's text (the report is written once and stays as it is):

1. The two sentences of Q1 need the rows per dataset and the control beside them (sections 3 and 4).
2. **The report's remark on the regressor's shared noise is wrong for Q1.** All runs of D see the same noise and turns, so their scatter may be too small. If this hid as much variation as a run of B shows in all, the interval of Q1 would be 0.2 percentage points wider on each side ([1.011, 1.024]), not 0.01, and that of Q2 0.07; with twice the standard deviation Q1 would be [1.006, 1.029]. Q1 stays above 1. The gain of D_S on the mean (0.992) is more fragile.
3. The accuracy table holds geometric means and does not say so.
4. The report's field `statements.P.Q1.sentence` speaks of "several datasets" for version P, which the spec forbids; the printed text has the right sentence.
5. "50 steps" are 49 calls per draw, because the lowest noise levels coincide.

**Post hoc, for understanding only:**

- *The single networks are not alike.* B is weaker in the mean spectrum of a cube (1.060 [1.035, 1.086]) and in the lowest spatial frequencies (1.090), better in the fine detail (0.938). The mean spectrum is a small network of its own, the same one in the specialist and the joint model.
  With the regressor's error in it B_S would give Q2 0.991 [0.986, 0.996]; the same exchange in the next three frequency bins would do as much. Without the mean spectrum in both methods Q1 would be 1.024 [1.017, 1.031], still further against diffusion.
- *Most of what B_S loses on flowers and HSI-Drive lies in the low and middle spatial frequencies* (bins 1-15): 4.8 and 4.6 % higher error there than B_1 (6 and 8 % in bins 1-3), 0.2 and 1.3 % in the fine detail. The cause is not known.
- *Finite K:* with many more than 32 draws B would be 0.4 to 1.9 % better; this moves Q2, not Q1.

**The sentence I would write in a paper:** with simulated readings, a known response and white noise of known level, one network for three datasets left the diffusion prior and the regressor without an established difference on the training sensor (1.002 [0.993, 1.012]), after a lead of 1.5 % for diffusion with separate networks (undecided on the 31 measured bands);
joint training at equal passes per dataset, and three times the steps, helped the regressor by 1.7 % relative to the diffusion prior. On another sensor, at 30 dB and without retraining, the single diffusion prior was 7 % more accurate on the mean of the three datasets (not established on HSI-Drive) than the single regressor, which had been trained for the first sensor only. It needs 1,568 network calls and 2.2 s per cube instead of 2 to 8 calls and 0.01 to 0.04 s.

## 8. Predictions: 3 of 8

| Prediction | Outcome | |
|---|---|---|
| 1. The reading chooses the right dataset for at least 99 % of the cubes | lowest 99 of 100 | holds, at the limit |
| 2. Joint over separate 0.98-1.04 (oral 0.95-1.03) | 0.992-1.018; oral 0.970, 0.995 | holds |
| 3. Q1 not established or "less than 3 %", 0.985-1.015 | 1.018, established for the regressor | fails |
| 4. Q2 0.97-1.00, below 1 on flowers, open on HSI-Drive | 1.002; the two parts per dataset came true | fails |
| 5. P worse than S for both methods on every dataset, oral by at least 5 % | D on flowers 1.012 [0.994, 1.029]; the other five came true | fails |
| 6. Q1-P below 1, 0.90-0.99 | 1.036, established for the regressor | fails |
| 7. 300 epochs gain less than 2 %, B more than D | flowers B 1.4, D 2.4 %; HSI-Drive B 2.5, D 5.3 % | fails |
| 8. Networks of another dataset at least 2 times worse | 2.4-10.4 times | holds |

3, 6 and 7 erred in the same direction: I expected joint and longer training to help the regressor less than they did.

## 9. Limits

- Simulated readings, known response, white noise of known level; three fixed datasets with the same band grid, patch size and sensor. Nothing follows for a fourth dataset.
- The flower and HSI-Drive cubes are other patches of the same classes and recording runs as in Phase 5: measured again, not independently repeated.
- Oral: 13 inferred person groups in three folds. 120 of the 150 test patches are training or monitoring patches of *another* fold (ruling 5). If the persons of a fold share an effect of 2 %, the oral interval covers 85-94 % and that of the mean 89-93 % instead of 95 %.
- Rulings 8 and 9 (which step of an oral part is kept; how cubes count in the oral factors) favour B by about 0.4 % on oral patches and 0.1 to 0.15 % on the mean of Q2. This was known when they were made. Q2 is undecided with them.
- One departure from the recipe of Phase 5 helps the regressor: its floor was lowered from 1 % to 0.4 % for oral patches before the trainings, because it would have been blind to the noise there. By how much it helps was not measured.
- The control is one run per method and dataset, none for oral patches. Its run scatter is taken from the 100-epoch specialists.
- One design per method and the size of a specialist for the joint network. B gets each dataset in its own spectral coordinates, D plain bands; a common basis for B was tried for three epochs only (1 to 4 % worse in the loss). B had more design work than D before this phase.
- An error of mine, found before any test cube was scored: the first freeze was refused because my check compared the sha256 of a file that the training rewrites (ruling 12).

## 10. What could settle the open point (not planned, needs the user)

- 300-epoch specialists on oral patches (12 runs), and a second and third 300-epoch run on flowers and HSI-Drive (8 runs): how much of Q1 remains against specialists with as many steps, also on oral patches. This does not separate steps from datasets (section 4).
- A better cube-mean part for B: it could decide Q2 and the comparison on HSI-Drive. It would need new test cubes.
