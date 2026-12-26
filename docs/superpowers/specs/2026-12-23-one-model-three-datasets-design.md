# Phase 6: one model for three datasets (flowers, HSI-Drive, oral), the networks of Phase 5

**State: approved by the user on 2026-12-24 ("同意，开始"), after the draft of commit d77f928. Later changes are rulings, at the end.** Results: `docs/superpowers/plans/2026-12-26-one-model-three-datasets-RESULTS.md`. Oral data: ODSI-DB, Hyttinen et al., Applied Sciences 10(20):7246, 2020; Zenodo 13980878; CC BY-NC-SA 4.0. The user chose on 2026-12-23: train one model on the training patches of all three datasets, score it on the test cubes of each dataset separately, and score the models of one dataset on the other two as an addition ("可以").
This also ends the pause of the oral dataset; it replaces sections 3 to 5 of `2026-12-21-oral-dataset-design.md`, whose networks are out of date. A first draft was checked by three independent reviews (statistics, code, data); section 10 says what they changed.

## 1. Question

The user expects that one diffusion model copes better with several datasets than one regressor. Two readings, and both are answered:

- **Q2, "which is the better single model?"** One network of each kind, trained on all three datasets, scored on each.
- **Q1, "does having several datasets favour diffusion?"** Compared with networks trained for one dataset, does the regressor lose more by joint training than the diffusion model?

Beside them **Q3**: how much worse is a single model than a specialist per dataset?

Phase 3d agrees with the user on HSI-Drive (joint training cost the regressors 16 and 35 % and the diffusion model 2 to 8 %) and shows nothing on flowers, with networks that both lost to the classical filter W, one diffusion run, and a regressor whose start was itself spoiled by mixing the datasets. It is asked again with the
networks of Phase 5: B_W, the diffusion model centred on W, and D_WA, the strongest regressor on the training sensor.

## 2. What was measured before this was written

100 monitoring cubes per dataset, no file of a test list (`Diffu_results/logs_p6/`, on disk only).

- **A reading tells its dataset.** With a mixture of 256 Gaussian fields per dataset (Phase 5's W_mix) the most likely dataset is the true one for all 300 cubes at 60, 40, 30 and 20 dB and on device 2, and for 299 of 300 with 5 states at 20 dB. With one field per dataset it is wrong for up to 17 %.
- **One pooled field is a bad start:** W with it is 7-23 % worse than with the dataset's own field on flowers and HSI-Drive and 57-124 % worse on oral cubes.

So "three specialists and a switch that reads the dataset off the reading" loses nothing, at three times the storage. **This switch is the reference everywhere**, and a joint network is of practical use only if it is as good. It also follows that a loss from joint training can come only from limited capacity and training, not from a doubt about the dataset.

## 3. Two versions of "one model"

| | Version S: one large network, small tables per dataset (main) | Version P: one of everything |
|---|---|---|
| Image network (59 M weights) | one, trained on all three | one, trained on all three |
| Field, eigenvectors, start W | the dataset's own, chosen by the reading | one pooled field |
| Cube-mean part (3 M weights) | the chosen dataset's own | one |
| Factors (alpha, rho, the regressor's) | the chosen dataset's own | one set |
| Turns in training | each cube by its dataset's rule (flowers all 8, the others left-right) | the same |
| Turns in use | the chosen dataset's | left-right |

Both methods get the same version of everything. **S is what one would build** and carries the two main statements. **P is "one model" in the strictest sense.** It changes the start as well as the training data, so a difference there cannot be assigned to "several datasets" alone; it is reported with fixed sentences (section 6), not judged.

Details, fixed here:

- **Choice of the dataset (S):** the mixture with the highest evidence for the reading; K = 256 for every dataset and oral fold, not searched again. In training the field is the cube's true one, for both methods. The share of right choices is measured on the monitoring cubes at 60, 40, 30 and 20 dB; below 99 % on a dataset, version S does not start and the user is asked.
- **What the network sees.** B_S gets every cube along its own dataset's principal directions (31 for flowers, 25 for HSI-Drive, 31 for oral, padded to 64 channels), each scaled to that dataset's size. The channels therefore mean different spectra in different datasets, and the error channels tell them apart. A common basis was tried for three
  epochs and was 1-4 % worse in the loss. D_S sees bands. No network gets a dataset label.
- **Cube-mean parts.** S: those of the specialists with the same seed (59 M weights are shared, 3 M are not; on flowers and HSI-Drive seed 47 takes the part of seed 42, because Phase 5 has five). A shared part was tried and was 2-7 % worse even with three times the steps; its size also follows the dataset's number of directions, so it could only be shared with padding. P: one part on the pooled field, 27,000 patches, 24,000 steps (three times the recipe, so each dataset gives as many as before).
- **The regressor's floor.** D_WA is told the noise only through W's error map, which is cut off below 1 % of the range. This was set for flowers (43 % of the values are cut there). Oral patches are so smooth that 95-97 % would be cut: the regressor would be blind to the noise there and its oral loss would count half. Oral cubes therefore get
  0.4 %, which cuts about 37 % (flowers 43 %, HSI-Drive 33 %), in the oral specialist and in D_S. Flowers and HSI-Drive keep 1 %. For D_P, which has one floor, a pilot of 5 epochs on fold 0 decides between 1 % and 0.4 % by the monitoring cubes. This is the one departure from "unchanged"; it helps the regressor.
- **Pooled field (P):** mean of the three mean spectra; per frequency bin the mean of the three covariances, plus the covariance of the three means in the bin of the cube mean. Its factors come from 200 monitoring cubes per dataset, each cube weighted by its error under W. Training losses are not re-weighted; oral patches then start with 22 % of the loss of both methods.

## 4. Data

- **Training:** 9,000 patches per dataset, 27,000 per epoch, 100 epochs, so every dataset gives as many steps as in its own model. Flowers and HSI-Drive: the lists of Phase 5. No flower network may be trained on P025-P100.
- **Oral images:** the rules of the Phase 4 spec, section 2 (154 Specim images, 13 inferred person groups, three folds over persons; per fold 9,000 training, 800 monitoring, 68 calibration and 50 test patches), with **at most 2,000 training patches per person** (one person supplied up to 40 % before). The build of 2026-12-21 was stopped after
  4 of 13 groups; it is made again in a new folder, and the unfinished one stays until the user says that it may go.
- **Kept out of the oral test draw:** every patch that anything has scored so far (1,135 names: probe, calibration and monitoring patches of the trial build, the patches of the reviews, four trial test patches from a code check of 2026-12-21) and every patch that shares a pixel with one. They are matched by group, image and position, not by path; a name without a match stops the build.
- **New test cubes for flowers and HSI-Drive** (those of Phase 5 have been scored), drawn once with seed 0 from file names before any method runs: flowers, 2 patches per class P025-P100 from two source images that no list holds (152); HSI-Drive, 100 patches of the 12 test runs without a shared pixel with a listed or scored patch. Both draws are possible (counted).
  They are other patches of the same classes and the same recording runs (HSI-Drive: almost all from the same images). So the specialists' comparison is measured again there, but not independently repeated.
- **Oral test cubes:** 150 patches, 50 per fold.
- **Clusters** are the flower class (76), the recording run (12) and the person group (13), stored with every list and used by every standard error.
- **Licence and privacy.** ODSI-DB is CC BY-NC-SA 4.0. No oral image, patch, reconstruction or picture of one goes into the repository, a public page or wandb. The oral lists and per-cube records link images to inferred persons; they stay on disk, and the repository gets their sha256, counts and summary numbers. No date or recorded value is written anywhere.
  README and every public text name the source and the licence.

## 5. Networks

| | Trained on | Folds and seeds | New runs |
|---|---|---|---|
| B_W, D_WA specialists, flowers and HSI-Drive | one dataset | seeds 42-46 (Phase 5, frozen) | 0 |
| B_W, D_WA specialists, oral | the fold's oral patches | fold 0: 42, 45; fold 1: 43, 46; fold 2: 44, 47 | 12 |
| B_S, D_S | all three | the same | 12 |
| B_P, D_P | all three | folds 0, 1, 2: seeds 42, 43, 44 | 6 |
| Control: B_W, D_WA with **300 epochs**, flowers and HSI-Drive | one dataset | seed 42 | 4 |

- **34 new trainings.** Different seeds in every fold, because equal ones would start from the same weights and see the flowers in the same order, and would not count as separate runs.
- **Why the control:** a joint network takes three times as many steps as a specialist, and the specialists were still improving slowly at the end, B_W more than D_WA. A gain of joint training could then be longer training and nothing else. The control has the steps of a joint run and one dataset. Reported, not judged.
- Everything not named here or in section 3 is the recipe of Phase 5: B_W by its rulings 10-12, D_WA by rulings 10 and 15, with all its additions. D_WA was chosen with Phase 5's test results known; the development cubes gave the same choice. D_WR was made for changed sensors, which are not the question here.
- **Epochs:** per dataset the loss on its clean monitoring cubes (248 flowers, 800 HSI-Drive, 800 oral) over the loss of the untrained network on the same draws; a joint network takes the lowest mean of the three. alpha, rho and factors: as in Phase 5; oral: 200 patches, 100 from each of the fold's two monitoring persons; its cube-mean part stops on 200 others, chosen the same way.
- **"Does not learn"** means a non-finite loss, or a clean monitoring loss above the start's on any dataset at epoch 20. A change after that needs a ruling before a test cube is read and restarts all joint runs of both methods.
- Networks are frozen in one file before the first test cube is read; one scoring run from one export; one report.

**Before the trainings start, all on training or monitoring cubes, and all must pass:** (1) every flower and HSI-Drive item of the joint dataset equals the specialist's item of the same epoch, the noise changes from epoch to epoch, no file is on a test list; (2) with an untrained network the joint trainer gives a loss of about 1 per dataset, and on flowers alone the loss and
gradient of Phase 5's trainer; (3) the untrained sampler gives W's posterior on an oral and on the pooled field; (4) saving and resuming gives the same next step, and a run refuses another prior or list; (5) two short epochs, four trainings on one GPU: the loss falls on every dataset; (6) the whole chain up to the report on a few monitoring cubes, where a Phase 5 specialist scored by the new
code gives the old values to 1e-4; (7) the frozen files of Phase 5 keep their sha256.

## 6. Scoring and statements

Device 1, sequential, 60, 40, 30 and 20 dB (judged as their mean); device 2 at 30 dB (reported). **RMSE in % of the range on the 64-band grid decides**; it is also given on the 31 bands, and a verdict that would differ there is marked. B_W: 32 draws, 50 steps. Also reported: W, W_mix, W_mix over all three datasets; every SNR alone and the mean of 40, 30 and 20 dB
(at 60 dB nearly the whole error on oral patches is noise of the images themselves, which pulls every ratio there towards 1); flowers without the five classes recorded within 10 minutes of a training class; CRPS and coverage of B_W; storage, calls and seconds.

**"1" is the switch:** the specialist that the reading picks, with the same pick for S and for both methods. If a pick is wrong, the results with the true specialist stand next to it. Oral cubes are picked with their fold's mixture. The switch of B_W and that of D_WA are rows of the accuracy table.

**Intervals.** Mean log ratios per cube, equal weight for the three datasets.
- Cubes: cluster-robust (CR1) with the clusters of section 4. An oral patch is compared within its fold; all 150 weigh the same.
- Specialists' runs: s²/R on flowers and HSI-Drive (4 df); on oral the variance inside a fold, pooled over the folds (3 df).
- Joint runs: one joint run is scored on all three datasets, so its error is shared. For a mean over the datasets each run gives one value, its mean deviation from the runs that score the same cubes, centred inside the fold: var/6 with 3 df for S. For P, flowers and HSI-Drive only: var/3 with 2 df; for its oral row the larger of this and S's.
- Welch-Satterthwaite df. Simulated coverage with this formula is 94-95 %. Next to every oral and mean result stands the interval from the three fold means alone.

**Main statements, version S, mean over the three datasets. Two-sided t tests, Holm over the two; the smaller p must be below 0.025, the other below 0.05.**

| Result | What is written |
|---|---|
| **Q2: B_S / D_S** below 1, no dataset with an interval above 1 | "the single diffusion model is the more accurate one, by x %" |
| **Q1: (B_S / B_1) / (D_S / D_1)** below 1, no dataset with an interval above 1 | "having several datasets favours the diffusion model, by x %"; "costs the regressor more" only if D_S / D_1 is itself above 1 |
| either of them above 1 | the same sentence for the regressor |
| one dataset below 1 and another above | "depends on the dataset"; only the rows per dataset are written |
| Q1's interval inside 0.97-1.03 | "having several datasets changes the balance between the methods by less than 3 %" |
| otherwise | "not established", with the interval; never "equal" |
| Q2 holds and Q1 does not | "the single diffusion model is the more accurate one, by about the lead it also has with separate models; no effect of the number of datasets was found" |

"On all three datasets" needs three intervals on the same side. If Q1 holds, the control stands beside it: how much of the ratio longer training alone gives.

**Reported, 95 % intervals, not corrected for their number:** every dataset's row, also where B_W loses; device 2; Q3 as J / 1 per method, version and dataset ("at most 5 % worse than the switch" if the upper bound is below 1.05; "worse" if the lower bound is above 1, also within the 5 %); and version P:

- Q1-P or Q2-P below 1: "with one network **and** one set of statistics the diffusion model loses less (is more accurate); this is the cost of both together".
- Q1-P below 1 and Q1-S not: with it the sentence "nobody has to accept this handicap, because the reading tells the dataset; without it no difference was found". It is then not written that the user's expectation is confirmed. If the user wants to know which half is the cause, specialists on the pooled field (8 runs) can tell; not planned here.

**Expected precision** if the cubes scatter as in Phase 5: half-width of the mean 1.0-1.4 % for S; a true 2 % is found in 70-95 % of cases. If they scatter as in Phase 3d, 2.5-3 % (possible for P). The scatter of Q1 itself is not known.

**Addition, no new training: networks of one dataset on the other two.** With their own statistics, 30 dB: flower and HSI-Drive specialists (seeds 42-44) on all cubes of the other datasets, the six oral ones on all flower and HSI-Drive cubes. RMSE over the right specialist's; B_W over D_WA per pair; reported. Phase 3d found 4 to 5.5 times for both.

## 7. Predictions

A prediction holds only if every number lies in its range; "below", "above" and "not established" refer to the rules of section 6.

1. The reading chooses the right dataset for at least 99 % of the test cubes, per dataset and setting. (Partly known from the probe; on oral patches also given without its two persons.)
2. D_S / D_1 and B_S / B_1 between 0.98 and 1.04 on flowers and HSI-Drive, and between 0.95 and 1.03 on oral patches, where the own training set has 6 or 7 persons.
3. **Q1: not established or "less than 3 %", estimate between 0.985 and 1.015.** The user's expectation counts as met if Q1 holds below 1.
4. **Q2: estimate between 0.97 and 1.00**; below 1 on flowers (0.95-0.99), not established on HSI-Drive.
5. Version P is worse than version S for both methods on every dataset, on oral patches by at least 5 %.
6. Q1-P: interval below 1, estimate between 0.90 and 0.99.
7. The 300-epoch control improves both methods by less than 2 %, B_W by more than D_WA.
8. Networks of another dataset are at least 2 times worse than the right specialist, both methods.

My record: 13 of 21 graded predictions of Phase 5 were right.

## 8. Limits known now

- The three datasets are fixed and few: the result says nothing about a fourth. All have the same 31 bands, patch size and simulated sensor, white noise of known level and a known response.
- "One model" of version S is one large network plus a small set of tables and a 3 M-weight part per dataset. Version P has none of these, but starts from a worse W.
- Oral: 13 inferred person groups; every person is a test person in one fold and a training or monitoring person in others. The runs of a fold share their training persons, which the intervals hold only in part: if folds differ by 1, 2 or 4 %, the coverage of the oral interval falls to about 92, 85 or 72 %. Epoch, alpha, rho and factors of a fold rest on two persons.
  The rule for choosing the dataset was found on patches of two persons who supply 22 of the 150 test patches.
- Equal epochs, not equal steps: see the control in section 5.
- B_W had more design work than the regressor before this phase (Phase 5 results, section 5). That affects Q2, much less Q1, which compares each method with itself.
- The joint networks have the size of the specialists. A larger one might lose less; not tested. Left-right turns for oral patches are the cautious choice, not measured to be better.

## 9. Work and cost

Code: (1) the oral build with the exclusion and the cap per person, its fields, mixtures and parts, the pooled fields; (2) a joint dataset made of three, which passes on the epoch and a dataset index; (3) a joint trainer for B_W with one field, basis and turn rule per cube; (4) the new test lists; (5) new scripts for parts, epoch choice, freeze, scoring and report with their
own manifest and record prefix `p6_`. Phase 5's scripts, manifests and records stay as they are. Each part is tested and reviewed before use. The optimizer's state is kept only in the newest checkpoint, which cuts the disk use to about a third.

| | GPU hours | On GPUs 2-6 |
|---|---|---|
| 34 trainings (a joint one 22-26 h, a specialist 7-9 h; the long ones first, four or five per GPU) | about 155 | about 35 h |
| Pilot of the floor, cube-mean parts, epoch choice | about 18 | about 4 h |
| Scoring | about 18 | about 4 h |

About 43 h of machine time once the code is ready. Disk: about 1 TB (2.7 TB if the optimizer's state were kept everywhere); 15 TB are free.

## 10. What the three reviews changed (2026-12-24, before approval)

Statistics: different seeds per fold; the variance of joint runs written out; Q2 raised to a main statement, because it is the user's literal question; version P taken out of the judged family; sentences fixed for every outcome, also for "no difference"; the 300-epoch control; the switch defined; predictions made gradable. Code: cube-mean parts per dataset in version S (a shared one cannot be built as the
draft said, and would have lost 5-13 % at the old number of steps); the network's coordinates stated; the checks before the trainings; costs. Data: the regressor's floor for oral patches (two reviews found it independently); the exclusion of all oral patches scored so far; the draw and the clusters of the new test cubes; the cap per person; privacy.

A correction to the Phase 4 spec follows from this: it says that no oral test patch was scored. A code check on 2026-12-21 had scored four patches of the trial build's test list. The build will be drawn again without them.

## 11. Rulings

All of the following were written before an oral patch of the new build or a new test cube was drawn, unless a ruling says otherwise.

**Ruling 1 (2026-12-24), the oral patches kept out of the test draw.** Two changes to section 4. (a) The list has 5,121 names, not 1,135. The tests of the new code scored more patches of the trial build (W's error, mixture evidence, monitoring losses, 3,683 names in all); every other monitoring and calibration patch of the trial build was added, so that no test has to be
traced by hand. (b) Pixel overlap is computed from the true size of every image. 49 of the 154 images are not 512 x 512; the review had assumed that all are, and up to 5 of 50 patches per fold that it called new share a pixel with a scored one. All three folds can still be drawn: 50 patches each, from 36, 42 and 42 images, every test person present.

**Ruling 2 (2026-12-24), how the trainings are run.** No change to what a network learns from.
- B_W on the oral and pooled fields draws sequential readings only. These fields have no tables for snapshot readings, without which one such item takes a minute. B_W never sees a reading: its cubes, noise levels and noise are the same, bit for bit.
- The 300-epoch control saves every third epoch (100 checkpoints to choose from, as every run) and is therefore checked at epoch 21 instead of 20.
- No run has a time limit; the 12 oral specialists start when every joint run has been checked at epoch 20.

**Ruling 3 (2026-12-24), how the report reads what section 6 leaves open.**
- "Depends on the dataset" is decided first, whatever the mean says. If the mean is significant and one dataset has its interval on the other side of 1, the statement is not made.
- If Q1 is established and its interval also lies inside 0.97-1.03, the 3 % sentence is added; prediction 3 then counts as failed.
- "By about the lead it also has with separate models" is followed by the measured B_1 / D_1, with "not established" if its interval includes 1.
- The rows of flowers and HSI-Drive alone take the variance of the joint runs from the six runs of S that score the same cubes (s^2/6, 5 df), for P from its three (s^2/3, 2 df). For P's oral row the variances per run are compared and the larger one is divided by P's three runs.
- A cube of flowers or HSI-Drive is picked once per fold; the switch is the mean over the three picks.
- The control has one run per side; its interval also holds the variance between the five specialists for both sides.
- "Worse" in prediction 5 means an interval above 1, "by at least 5 %" an estimate of at least 1.05.
- The interval from the three fold means alone leaves out what the folds share (the test cubes and specialists of flowers and HSI-Drive). For the mean over the datasets it covers about 91 % instead of 95 %, and the report says so.
- If persons of one fold share an effect, not only the oral interval is too narrow (section 8) but also that of the mean: at 2 % its coverage is 89-92 %. This is stated with the results.

The rulings below were written on 2026-12-24 after the oral patches, the test lists and the fields had been made and an independent review had read the code and the lists, before the first of the 34 trainings started and before any network was scored.

**Ruling 4, the floor of D_P is 0.4 %.** The pilot of section 3 (fold 0, 5 epochs, 64 monitoring cubes per dataset): geometric mean RMSE 0.9751 % of the range with either floor, 0.4 % ahead by 0.001 %. The rule takes the lower one; in truth it makes no difference (1 % is better on flowers at 20 dB and on oral patches, 0.4 % on HSI-Drive and at 60 dB).

**Ruling 5, what is not literally true of the oral test patches.** Nothing is drawn again; no number of B against D depends on it.
- The folds are crossed over persons. 120 of the 150 test patches are training (118) or monitoring (4) patches of another fold and are read there before the freeze, so "frozen before the first test cube is read" holds fold by fold. No field, mixture, network, cube-mean part, factor or epoch of a fold uses a patch of that fold's test persons. One decision crosses the folds: the floor
  of D_P (ruling 4), taken on the two monitoring persons of fold 0, who supply 10 test patches of fold 1 and 12 of fold 2; none of these shares a pixel with the cubes used.
- The list of excluded patches misses 387 training patches of the trial build on which one of the spec's reviews had measured W's error and the mixture evidence. None is a test patch, but 20 test patches (10 in fold 1, 10 in fold 2) share a pixel with one.
- One person has a second pair of nearly identical images (0.1 % of the range apart). They never cross a split. 102 positions of this scene are twice in fold 0's training list, and two test patches of fold 1 have their twin on the list of excluded ones.

**Ruling 6, sentences of section 6 that could claim more than the numbers.** Found by planting effects into synthetic records; no estimate, interval or test changes. Both methods are treated alike.
- Under Q1 and Q2 the three rows per dataset are printed for every outcome, and the sentences say "on the mean over the three datasets". An effect of a single dataset can otherwise read as a general one, and opposite effects as none.
- "By about the lead it also has with separate models" is written only if B_1 / D_1 is established in the direction of Q2. Otherwise: "whether it also has this lead with separate models, or owes it to the joint training, is not established". The second half becomes "no effect of the number of datasets was established on the mean over the three datasets".
- Q2-P: "this is the cost of both together" is dropped, because Q2-P does not compare with separate models. Instead B_1 / D_1 stands behind it.
- The remark that nobody has to accept the handicap of version P is written in both directions, with "no difference was established on the mean".
- Q3: "worse, by more than 5 %" if the lower bound is above 1.05.
- If a statement "depends on the dataset", its mean is left out everywhere in the text. The interval of the three folds alone stands at every main, oral and mean line, and the notes on its coverage (ruling 3) are printed.
- The regressor's runs all see the same noise and turns, those of B_W do not (Phase 5, ruling 14). If this hid as much variation as a run of B_W shows in all, the intervals of Q1 and Q2 would be wider by about 0.01 percentage points (0.04 with twice as much). Stated, not corrected.

**Ruling 7, the queue.** Checks, cube-mean parts and epoch choices get one place per GPU besides the trainings, so that "does it learn" is answered soon after epoch 20 also when few GPUs are free. Only GPUs 2-6 on which nobody else runs get new jobs, so the trainings can take longer than the 35 h of section 9.

The rulings below were written on 2026-12-24 after the last part of the independent review, while the first 22 trainings ran (epoch 4 of 100). No cube-mean part of this phase had been trained for use, no epoch chosen and no trained network scored. The review measured them on training and monitoring patches with untrained image networks; no test patch was read.
They change nothing that a running training sees.

**Ruling 8, which step of an oral cube-mean part is kept.** The step with the lowest mean over the fold's two monitoring persons of (loss / the field's or W's loss), for both methods; before, both persons' losses were summed. In fold 1 five patches of one person hold 80 % of that person's loss and decided the step alone: the part of B_W was stopped at step 250-1,250 of 8,000
and was then nearly useless, that of the regressor hardly changed. On persons who take no part in the choice the new rule makes B_W 0.4 % better in fold 1 (five of six persons gain) and the regressor 0.1 % worse; nothing changes in folds 0 and 2. The parts of version P already use the mean over their datasets. A part states its rule, and scoring and epoch choice refuse another one.

**Ruling 9, how cubes count in the oral factors.** In alpha, rho (B_W) and the regressor's factors every oral monitoring patch counts by 1 / its own error energy under the Gaussian estimate, as the cubes of the pooled worlds already do; before, plain sums. Again five patches of one person would decide the factors of fold 1. The judged number is a mean of log ratios, in which every patch counts
the same. On persons who take no part: fold 1 B_W -0.9 %, regressor -0.4 %; fold 0 both -0.5 %. The factors of flowers and HSI-Drive stay those of Phase 5.

**Rulings 8 and 9 favour B_W, and this was known when they were made.** Together they move B/D by about -0.4 % on oral patches and -0.1 to -0.15 % on the mean over the three datasets (expected half-width of its interval 1.0-1.4 %); in Q1 most of it cancels, because B_1 and B_S share parts and rules. The report says so. They were not compared on trained networks first, because
that would have been a choice made after seeing B against D.

**Ruling 10, what the freeze refuses.** A network without a passed check at epoch 20 (21 for the control), and one whose checkpoints are not the very files on which it was checked and its epoch was chosen. If trainings have to be repeated, their whole run folders are moved away first.

**Ruling 11 (2026-12-25), the trainings were interrupted once, for a server update.** Written after they went on and before any epoch of a joint run was chosen or any test cube scored. On 2026-12-25 between 05:38 and 05:52 UTC every running training was stopped right after a complete checkpoint: 9 of the 34 had finished, the joint regressors
stood at epoch 77-82, the joint diffusion networks at 66-73, the four oral specialists of fold 2 at 61-73 (all of 100), three of the four controls at 237, 240 and 294 (of 300). At 23:49 UTC the 25 others went on from these checkpoints with the same frozen code, arguments, optimizer and schedule; what a run had begun of the next epoch is discarded and trained again.
The GPU driver changed from 615.71.09 to 615.71.10, torch stayed 2.8.0+cu126. All checkpoints had the same sha256 after the update as before. Every run was stopped by the same rule and none by its loss. Tried before on one small training of each method (4 epochs, stopped after the second): at the end no weight
differed from the uninterrupted run by more than 0.003; the two runs differed already in epoch 1, before the stop (loss 1.0752 and 1.0743 for one method), because these GPUs do not repeat a training exactly.

**Ruling 12 (2026-12-26), how the freeze knows that a network is the one that was checked.** Written when the first attempt to freeze was refused, before any test cube was scored. Ruling 10 compared the sha256 of the checkpoint of epoch 20 (21) with the one stored at the check. That can never agree: the check reads the newest checkpoint, and as soon as
the next one is saved, the training rewrites it without the optimizer's state (section 9). It was an error of the check, found in all 34 runs alike; the tests had used files that are not rewritten. Now the loss of that epoch is compared, which was computed twice on the same cubes and draws, at the check and when the epoch was chosen, together with the starting loss, the
cubes, the field and the cube-mean part. All are equal to the last bit in all 34 runs. As before, the chosen checkpoint must have the sha256 it had when it was chosen (true for all 34), and a network without a passed check is refused. No network, epoch or number changes.
Before this, on the same day, the whole chain was run with the trained networks on 4 monitoring cubes per dataset (check 6 of section 5): 592 score and 25 pick records without an error. The report stopped because the four flower cubes were of one class (the test cubes are of 76); with a made-up second class in the trial only, it ran to its end.
