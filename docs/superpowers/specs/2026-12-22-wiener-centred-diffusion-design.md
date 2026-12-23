# Phase 5: a diffusion prior centred on W

Written and committed before any network of it is trained. On 2026-12-22 the user asked to go on and said that results are needed that support diffusion as the main model.
This spec gives diffusion the best design we can justify and fixes in advance what counts as support. W and the regressor D_W stay in every table; if the design does not win, that is the result.

## 1. Why this design

**The present prior loses because its denoiser is bad at low noise.** On the 68 calibration cubes per dataset, RMSE (% of the range) of the estimate of x_0 from x_t (`sensor/diag__p5_prior_headroom.json`):

| noise SD, % of the range | 0.5 | 3.8 | 17 | 36 | 102 | 307 |
|---|---|---|---|---|---|---|
| Flowers: diffusion prior / Gaussian field of W | 2.24 / 0.30 | 2.25 / 0.82 | 2.43 / 1.58 | 2.79 / 2.27 | 3.89 / 3.67 | 6.08 / 5.86 |
| HSI-Drive: diffusion prior / Gaussian field of W | 1.70 / 0.25 | 1.71 / 0.89 | 1.89 / 1.77 | 2.23 / 2.48 | 3.31 / 4.06 | 5.52 / 6.52 |

It cannot reproduce even a nearly clean input, yet on HSI-Drive it already beats W's field at high noise.

**A network can beat W.** The regressor D_W of the spatial-baseline spec starts from W. At epoch 37 of 100 its monitoring loss is 0.655-0.660 (flowers) and 0.546-0.554 (HSI-Drive); W itself scores 0.786 and 0.746.
(These numbers were read after that spec's rules were final; none of them changes.)

So: let the prior start from W and learn only what W misses.

## 2. The model B_W (`model/wiener_diffusion.py`, `--mode uncond_w`)

W's Gaussian field (mean spectrum mu, one covariance S per spatial-frequency bin) has a closed-form denoiser at every noise level s:
c(x_t) = mu + S (S + s^2)^-1 (x_t / sqrt(ab) - mu), with error covariance E(s) = s^2 S (S + s^2)^-1. The denoiser of B_W is

    D(x_t) = c(x_t) + e(s) * net([x_t, c, e(s)], t),    e(s): the SD of c's error per band.

- **Loss:** mean of ((x - c) / e - net)^2. 1.0 is W's own field. L2, because the sampler needs the conditional mean.
- **Noise levels** log-uniform in s over the old schedule. **Augmentation:** random flips and transposes.
- **Unconditional:** the network never sees a sensor. One prior per dataset serves every sensor, state set and pixel pattern.
- Network (59 M parameters, the input layout of the conditional family), batch 8, 100 epochs, learning rate and schedule as before. The epoch with the lowest monitoring loss is used.

**Sampler.** 50 deterministic steps, even in log s. At every step x_0 | x_t ~ N(D(x_t), rho E(s)) is conditioned exactly on y = H x + b + noise: a small system per frequency bin, or conjugate gradients
when pixels or states are missing. rho (noise level x bin) is the trained denoiser's error energy over E's, measured on 200 monitoring cubes. No pixel or frequency kernel, no fit on calibration cubes.
**With an untrained network its draws are exact draws of W's posterior** (tested against the closed form, sequential and snapshot).

**Point estimate:** W + the mean over K = 32 seeds of (draw with the network - draw with the zero network from the same start). The second term has mean W, so this only removes sampling noise.

## 3. Pilot (calibration cubes, no test cube)

One training per dataset, seed 42. Five settings (device 1 at 60, 40, 30, 20 dB, device 2 at 30 dB), 68 cubes each: W, D_W (three seeds), B+, B+f, B_W. Same contrasts and intervals as
`pilot_spatial_repair.py`; B_W has one run, so its interval holds no seed variance and is read as such. Written once: `sensor/diag__p5_pilot.json`.

**Gate:** B_W is more accurate than W over the four device-1 SNRs (interval below 1) on both datasets: go to section 4. On one dataset only: section 4 for that dataset. On none: stop and tell the user.
One revision of the design is allowed after the pilot, on calibration and monitoring cubes only, recorded as a ruling.

## 4. Test cubes, once, after the pilot

- B_W with seeds 42, 43, 44 per dataset (4 more trainings).
- **A fair opponent:** D_W trained with the same augmentation (cubes flipped before the measurement), three seeds per dataset. Without it a win of B_W could be the augmentation's.
- Settings: the five sequential ones on both datasets; on flowers also the 14 changed sensors, the five pixel patterns and snapshot mode.

**Statements, all RMSE unless said otherwise; ratios per cube, clustered, with seed variance:**

| | Statement | Holds if |
|---|---|---|
| M1 | B_W beats W on flowers, mean of four SNRs | interval below 1 |
| M2 | the same on HSI-Drive | interval below 1 |
| M3 | B_W beats D_W (the better of the two versions on calibration cubes) when the sensor changes without retraining: mean over device 2 and the 14 changed sensors, flowers | interval below 1 |
| M4 | B_W is not worse than D_W on the training sensor, both datasets, mean of four SNRs | upper bound below 1.05 |
| M5 | B_W's uncertainty is better than W's: CRPS, both datasets, mean of four SNRs | interval below 1 |

**What may be written.** "Diffusion is the best choice for this sensor" needs M1, M2, M3 and M4. If only M1 and M2 hold: "diffusion beats the classical method, a regressor with the same start is as good or better". If M1 or M2 fails, no
recommendation of diffusion for that dataset. Settings where B_W loses are listed next to the ones where it wins.

## 5. Predictions

1. Final monitoring loss (MSE in units of W's) at most 0.85 on flowers and 0.70 on HSI-Drive.
2. Pilot: B_W / W is 0.88-0.97 on flowers and 0.78-0.90 on HSI-Drive (mean of four SNRs). The gate opens on both.
3. B_W is within 5 % of D_W on device 1 (either way), and better than D_W on device 2.
4. B_W beats B+ by at least 25 % on both datasets.
5. 90 % coverage of B_W's draws lies in 0.85-0.95.

## 6. Limits known now

- The test cubes have been used for many comparisons since Phase 3. The design was chosen from calibration and monitoring cubes only.
- HSI-Drive's calibration cubes come from the monitoring runs that choose the epoch, for B_W and D_W alike. Its test cubes do not.
- White Gaussian noise of known level and a known response matrix. x_0 | x_t is treated as Gaussian with a stationary covariance at each step.
- B_W uses the same 9,000 training patches as W's field and D_W.

## 7. Cost

Pilot: 2 trainings of about 6 h, about 1 GPU h of evaluation. Section 4: 10 trainings, about 60 GPU h, only after the gate and after the user has seen the pilot.

## 8. Rulings

Three independent reviews of commit be89750 came back at 04:40 UTC on 2026-12-22, while the first two trainings were at epoch 53 of 100. **What had been looked at by then:** the reviewers had scored
mid-training checkpoints (epochs 7-40) of B_W and D_W on 6 to 32 of the 68 calibration cubes with 2 draws. No test cube was opened. The rulings below were written with those numbers known; they are
quoted where they mattered.

**Ruling 1 (development before the pilot).** The first two trainings (`uncond_w`, "version 1") are development runs, not the pilot. The design is now developed on **monitoring cubes only**
(`scripts/sensor/dev_wiener_diffusion.py`): on flowers the 248 monitoring cubes whose source image is in neither the calibration nor the test set, on HSI-Drive the monitoring cubes without the
calibration cubes (same recording runs: HSI-Drive has no others). Half of the clusters measure rho, the other half scores RMSE / W at device 1 (60, 40, 30, 20 dB) and device 2 (30 dB). When the design is
fixed, it is written here, and the pilot of section 3 scores it **once** on the calibration cubes. This replaces the "one revision after the pilot": after the pilot nothing is revised.
D_W is scored on the same development cubes, so every comparison made on the way is on record in `Diffu_results/logs_p5/dev/dev.jsonl`.

**Ruling 2 (versions 2 and 3 of the network's coordinates, and a separate cube mean).** Measured on the development cubes (epoch 53-55): version 1 improves the four strongest spectral directions, leaves directions
9 and up at 0.94-1.02 of W's error energy, and does not improve the cube mean (frequency bin 0: 0.95-1.10), which holds 22-38 % of W's error energy and is one coefficient in 4096 of the loss.

- *Version 2* (`uncond_w2`, commit 51228d7): network coordinates in the field's principal spectral directions, half of the loss weight even over the directions, extra loss terms on bins 0-3. It learned more slowly than
  version 1 (denoiser error energy over the field's at 15 % noise, HSI-Drive, epoch 2: 0.77 against 0.65) and was stopped after 6 epochs. Short runs of 1 to 3 epochs separated the causes: the even weights and the extra terms slow it
  down, the coordinates speed it up (epoch 2: 0.49; version 1 needs 5 epochs for 0.47). A learning rate of 3e-4 was worse than 1e-4.
- *Version 3* (`uncond_w3`), adopted for the next trainings: version 2's coordinates; the loss is |x - D|^2 over its expectation for the field (1.0 = W); 70 % of the noise levels log-uniform below 50 % of the range,
  30 % above; step 0 is drawn. Inputs: the removed noise x_t / sqrt(ab) - c, the estimate c - mu and the error SD, each scaled to its own size along each direction.
- *The cube mean* is learned by its own small network (`model/cube_mean.py`, `scripts/sensor/train_cube_mean.py`): the same unconditional denoising problem restricted to frequency bin 0, trained on the same 9,000 patches in
  minutes, 4 networks averaged, with the other noisy coefficients (i, j < 4) as context. It replaces bin 0 of D(x_t); rho is measured on the result. The whole stays one unconditional prior that knows no sensor.

Version 3 is adopted for the pilot if its mean log RMSE / W over the five development settings and both datasets is below version 1's, both with the cube-mean network. Both are reported.

**Ruling 3 (sampler).** The deterministic path returned draws that were too narrow (SD 0.87-0.95 of W's posterior with an untrained network, from 60 to 20 dB), so "exact draws" in section 2 was wrong. Now x_0 is drawn
from N(D, rho E) given the reading at every step, x_prev from the exact q(x_prev | x_t, x_0), and the last x_0 is returned: with an untrained network the draws have W's posterior mean and covariance at any number of
steps (tested on both real fields). The zero-network draw of the point estimate uses the same noise, rho = 1. The estimate targets the sampler's mean; x_0 | x_t is still approximated by a Gaussian, so a network that
is better than its B_W result shows is possible. Conjugate gradients: tolerance 1e-5, up to 20000 iterations (500 failed at 60 and 40 dB in snapshot mode).

**Ruling 4 (fresh test cubes).** Every source image of the 50 flower test cubes also has patches in the monitoring set that chooses epochs, and both test sets have been compared since Phase 3. Section 4 is therefore judged on
**fresh cubes** (`scripts/sensor/make_fresh_test_cubes.py`, `sensor/lists_fresh_test.json`, list sha256 a4aa87fc...): 76 flower cubes, one from each of the classes P025-P100 that no list contained before, and 100 unlisted patches of
the 12 HSI-Drive test runs that share no pixel with an old test patch. No flower network may be trained on P025-P100. The old 50 + 50 cubes are scored too and reported next to them; they decide nothing.
Limits: the flower result is about unseen classes; five of them (P031, P083, P070, P054, P035) were recorded within 10 minutes of a listed class, so M1 and M3 are also given without them; HSI-Drive has no unused run, the
12 runs were seen before and remain 12 clusters. This choice was made for cleanliness, but it is expected to help methods that carry over to unseen classes, and D_W is known to do that less well.

**Ruling 5 (opponents).** A statement about "the classical method" must hold against **W and W_mix**, a mixture of K stationary Gaussian fields fitted without a network on the same 9,000 patches
(`data_loader/field_mixture.py`; K from {1, 32, 128, 256} by the likelihood of readings of monitoring cubes). A statement about "the regressor" must hold against **each** of
- D_W: the three runs of the spatial-baseline spec;
- D_WA: trained like D_W with the cubes flipped and transposed before the measurement (B_W has that augmentation), 3 seeds per dataset;
- D_WR (flowers): D_WA trained on random sensors instead of one: half of the sequential items use device 1, the others device 1 blended with the measured response `ph5` at a uniform weight, shifted by -4 to 4 bands, with state gains
  exp(0.3 n) and 5 to 30 random states. Device 2 is never used in training. 3 seeds;
- each of them also **with a cube-mean part** of its own: a small network that regresses the cube mean from W's estimate of it, on the regressor's own sensors. B_W has such a part, and D_W is worst exactly there
  (bin 0 on flowers: 1.3-1.9 of W's error energy).

**Ruling 6 (statements; this replaces the table and the paragraph "What may be written" of section 4).** Fresh cubes, mean log ratio per cube, clustered, with seed variance (pooled over the two datasets per method). Each comparison is
reported as better / worse / undecided with ratio and interval.

| | Statement | Holds if |
|---|---|---|
| M1 | B_W beats W and W_mix on flowers, device 1, mean of four SNRs | both intervals below 1 |
| M2 | the same on HSI-Drive | both intervals below 1 |
| M3a | B_W beats W and W_mix when the sensor changes: flowers, mean over device 2 and the 14 changed sensors | both intervals below 1 |
| M3b | B_W beats every regressor of ruling 5 there | every interval below 1 |
| M4 | on the training sensor B_W is at most 5 % worse than every regressor, both datasets, mean of four SNRs | every upper bound below 1.05 |
| M5 | at the same point estimate, B_W's draws describe the error better: fair CRPS of the 32 draws, moved to B_W's point estimate, against a Gaussian around that estimate with (a) the field's posterior covariance scaled per frequency bin to B_W's own error energy on the cubes that measure rho, (b) the best regressor with the same kind of Gaussian error field | (a), (b): intervals below 1, both datasets |

Secondary, Holm-corrected over the two, in no headline: M6, 8 x 8 and 16 x 16 block means (CRPS, joint posteriors, against W, W_mix and the best regressor with a Gaussian error field); M7, 5 states at 40 and 20 dB, flowers (RMSE against all).

Text: "diffusion is the best choice for this sensor" needs M1, M2, M3a, M3b **and** intervals below 1 against every regressor on the training sensor on both datasets. With M1-M4 but not that: "one diffusion prior is the better choice
when the sensor changes; for a fixed sensor a regressor is within 5 % or better", with the numbers. Otherwise each row gives only its own sentence, for its own dataset; the changed-sensor sentences are about flowers only. A statement that fails is
"not established", never "as good". No seed, epoch or cube is added after the first record of section 4 exists. Every table has a column with network calls and seconds per cube (W: none; a regressor: 1 call; B_W: 32 x 50).

**Ruling 7 (fixed before the first score on a calibration cube by this script).** 50 steps, K = 32 (seeds 0-31), rho at 12 levels even in log s from 200 clean monitoring cubes (on HSI-Drive from other recording runs than the scored cubes'),
estimates of all methods clamped to [-1, 1], zero-network draws with rho = 1. The pilot (`scripts/sensor/pilot_wiener_diffusion.py`) supports no statement about B_W against D_W: B_W has one run there and D_W neither augmentation nor
a cube-mean part.

**Ruling 8 (the opponents as built, 2026-12-22 06:00 UTC; before the pilot).**
- W_mix: K = 256 was the most likely on both datasets (232 and 224 components in use). On the development cubes it beats W on HSI-Drive (RMSE / W 0.941 [0.910, 0.973], mean of four SNRs) but **not on flowers** (1.025 [0.998, 1.054]); W stays the
  classical opponent there and both stay in every table. K = 256 is the edge of the grid; it is not extended.
- D_WR (`--augment_cubes --random_sensor`, `data_loader/random_sensor.py`) is trained on the kinds of change M3 tests (shifts, gains, fewer states, blends, though with `ph5` and never with device 2). For it M3b is not "a sensor it never saw a relative of" but
  "one network trained for many sensors"; the text must say so. Its epoch is chosen by the loss on the clean monitoring cubes read under **its own training rule** (fixed draws), because the device-1 loss says nothing about other sensors.
- Epoch rule for every other network: the lowest loss of its own kind on the clean monitoring cubes (ruling 4), recomputed from the saved checkpoints; no averaging of weights (on the development cubes the average of epochs 91-100 of D_W
  was within 0.7 % of epoch 100, in both directions).

**Ruling 9 (corrections to section 4 after three reviews of its code, 2026-12-22 09:45 UTC; no pilot score and no test record exists).** The reviews rewrote the scores independently (agreement 1e-4 or better) and found the
statistics sound, but the following had to change.

- *Text of the second headline.* M4 bounds B_W's loss against a regressor, not the regressor's loss against B_W, so "a regressor is within 5 % or better" was not something it shows. With M1-M4 but without a win over every regressor on the
  training sensor on both datasets the headline is now: "On flowers, one diffusion prior is the better choice when the sensor changes, also against one regressor trained for many sensors (D_WR); on the training sensor it is at most
  5 % less accurate than every regressor, on both datasets", followed by the numbers of M3a, M3b and M4. The first headline is unchanged and also carries the numbers of M1-M4.
- *Rows.* M4 gets one sentence per dataset, M5 one per dataset and part ((a) the Gaussian field around B_W's own estimate, (b) the regressors); the headline still needs both datasets. A sentence that holds gives its size.
- *M6* is judged against the registered opponents only (W, W_mix, every regressor with a Gaussian error field). The Gaussian field around B_W's own estimate is reported next to it and decides nothing.
- *Readings where ruling 6 is silent, the hardest one on B_W each time:* M5 at device 1, mean of the four SNRs; "the best regressor" is every regressor, each must be beaten; M7 at 40 dB and at 20 dB, each against every opponent; Gaussians are
  clamped to the range like the draws; the draws moved to the estimate are 1.6 % too narrow because their own mean is taken out, which is corrected; on the changed sensors (flowers only) a method's seed variance is that of its own runs.
- *The regressors with a cube-mean part choose their own epoch:* the lowest loss after the cube mean has been replaced, on the same clean cubes and fixed readings (sequential ones only: the part reads no others). With the epoch of the bare
  network one of three flower runs lost 1.8 % (epoch 17 instead of 85), which would have favoured B_W.
- *Frozen networks.* Before the first test cube of a dataset is read, `sensor/p5_networks_<dataset>.json` is written once: the chosen epochs and the sha256 of every checkpoint, cube-mean file, mixture and prior of every method. Every record is
  checked against it, records made by different versions of the code are refused, and the scripts that choose epochs or train cube-mean parts refuse to run for a frozen dataset.
- *Seed variance:* pooled over the two datasets as ruling 6 says; the interval with each dataset's own runs is printed next to it, and a verdict that depends on the choice is marked.
- *A gate that opens on one dataset only:* section 4 is run on that dataset, its rows are written (M1 or M2, its part of M4 and M5, and M3, M7 if it is flowers), there is no headline.
- *Power with 3 runs per method* (simulated with the scatter of the development cubes): M3b is found in 31 % of cases if B_W is truly 2 % better than the best regressor on the changed sensors, 69 % at 3 %, 86 % at 4 %; with 5 runs 45 %, 85 %, 98 %. More cubes
  hardly help. The number of runs per method and dataset is fixed by a ruling before the first training of D_WA or D_WR starts, and is the same for all methods of a dataset.
- *Development look, on record:* one review scored version 3 at epoch 44 on 64 clean flower monitoring cubes under all 15 changed sensors (4 draws): B_W over D_W with its cube-mean part 0.960, over D_W 0.909, over W 0.858, over W_mix 0.831. Most of the gain
  over the regressor comes from 5 states (0.81, 0.91) and device 2 (0.94); on the other 12 sensors it is 0.95-1.005.

**Ruling 10 (what the development cubes still changed in the design, 2026-12-22 11:40 UTC; before the pilot, no calibration or test cube scored).** All numbers: 64 clean development cubes per dataset, RMSE / W, 4 draws extrapolated to
infinitely many; rho and the factors below from the other half. Scripts and scores in `Diffu_results/logs_p5/dev/`.

- *Calibrated denoiser.* Far from the training scenes the network says too much: along the weak spectral directions and at high noise the best factor for its correction D - c to the Gaussian denoiser c is 0.1 to 0.5, and at noise above the range its
  denoiser is worse than the Gaussian one on flowers (loss 1.08 to 1.16). So D' = c + V diag(alpha) V^T (D - c): alpha per frequency bin and eigen-direction, the least-squares factor in [0, 1.5] on the clean cubes that also measure rho, at the same 12 levels. No
  sensor is involved. rho stays one number per bin, measured on D'. (One rho per direction was tried: better on flowers, 2 % worse on HSI-Drive at 20 dB; dropped.)
- *Random turns while sampling.* At every step every draw shows the network x_t in a random turn and turns the output back. No extra network call.
  Both together, version 3 at epoch 66: flowers 0.841 -> 0.833 (device 1), 0.788 -> 0.782 (device 2); HSI-Drive 0.809 -> 0.798, 0.807 -> 0.794. Also tried: 12, 25 and 100 steps instead of 50; none was better on both datasets.
- *Symmetry of the scenes.* Turning a cube by all 8 symmetries of the square is right for close-ups of flowers and wrong for driving scenes, which have an up and a down (mean brightness slope along the rows -1.1e-3 per pixel, 7 standard errors from 0; along the columns
  3e-5). D_W, trained without turns, loses 4 % on HSI-Drive when it is averaged over the 8 turns, so it uses the orientation, and B_W was denied it. From now on the symmetry group is a property of the dataset (`spatial_records.SYMMETRY`): flowers 'square', HSI-Drive
  'mirror' (left-right only), for **every** method: B_W's training and sampling, D_WA's `--augment_cubes`, all cube-mean parts. Continuing version 3 for 4 epochs from epoch 79 on HSI-Drive: 0.803 with all turns, 0.794 with left-right turns; on flowers no difference in the loss. So
  B_W on HSI-Drive is trained again from the start with `--symmetry mirror` (`uncond_w3_drive_mirror_s42_b64`, started 11:10 UTC); the flower run stands. The pilot waits for it.
- *Tried and dropped:* 30 % draws of the field among the image network's training cubes (no gain in 4 epochs on flowers).
- *The regressors get the same help.* What ruling 5 calls "with a cube-mean part" (`+cm`) is now the regressor with everything B_W has: its estimate averaged over the dataset's symmetries (8 or 2 calls), then its own cube-mean part, then its correction to W scaled by
  factors per frequency bin and direction, fitted like alpha on the same clean cubes, read by the sensors it was trained for (device 1; D_WR: its own random rule) at 8 noise levels from 60 to 20 dB and interpolated in log sigma. The factors belong to the training: they are not
  fitted again for a changed sensor. On the development cubes this improves D_W with its part from 0.887 to 0.871 (flowers; HSI-Drive 0.826 to 0.823 without the average over turns). The bare regressors stay in every table.
- *Text.* In the report "with its cube-mean part" becomes "with the additions B_W has". M5 (b) and M6 compare scores that contain the difference in accuracy, so their sentences say "a lower CRPS" and give the RMSE ratio; only M5 (a) is about the description of the error at one estimate.

**Ruling 11 (after two reviews of ruling 10's code, 2026-12-22 13:10 UTC; still before the pilot).** Independent recalculations of the factors, of rho and of the regressors' `+cm` method agree with the code to 1e-8 or better. Changes:

- *Signs of the eigenvectors.* The inputs and outputs of B_W's image network and of every cube-mean part are coordinates along eigenvectors of the prior, and the sign `eigh` returns differs between CPU and GPU (the GPUs used here agree). On the CPU the trained flower network lost half of its gain without an
  error. The vectors of the training GPU are now stored next to each prior (`spatial_prior_<dataset>_basis.npz`) and every loader takes the signs from there. No finished number is affected: everything was trained and scored on the GPUs.
- *D_W on HSI-Drive is not averaged over turns.* It was trained without them and the average makes it 1.2 % worse there (three seeds, [1.005, 1.018]), which would have favoured B_W; on flowers the average helps it (0.2 to 0.4 %) and stays. D_WA and D_WR are averaged over the turns they are
  trained with. Continuing version 3 on HSI-Drive without any turns was not better than with left-right turns (after four epochs the loss is equal at ten of the twelve noise levels and 2 % higher at the two highest), so B_W keeps 'mirror'.
- *The changed-sensor sentences* say "on average over 15 changed sensors" and name the sensors on which B_W is less accurate than at least one opponent.
- *M6* is given with the RMSE ratio of the block means themselves; the records hold it.
- *rho and alpha* are measured on all 248 clean cubes on flowers and on 200 per half on HSI-Drive (ruling 7 said 200 for both). Five of the 248 come from source image P022/82, which also has training patches. On HSI-Drive the clean cubes that choose epochs overlap the calibration cubes'
  recording runs and pixels (there are no others); alpha and rho come from other runs.
- *Test cubes* are read from the standard data folder only.
- *Version 3 against version 1* (the rule of ruling 2; both with everything of ruling 10, cube-mean part included, mean of five development settings): flowers 0.822 against 0.859, HSI-Drive 0.802 against 0.820. **Version 3 is adopted.** Chosen epoch on flowers: 100 (`uncond_w3_flower_s42_b64`).
  These HSI-Drive numbers used networks trained with all turns and a part trained with left-right turns; the final HSI-Drive network is `uncond_w3_drive_mirror_s42_b64`, its epoch chosen by the same rule. With that the design is complete, and the pilot runs once.
- *Correction to ruling 10:* "at noise above the range its denoiser is worse than the Gaussian one on flowers" holds only at the three highest of the twelve levels, noise 14 to 79 times the range; at 6 times the range it is still 4 % better.

**Ruling 12 (the final design, 2026-12-22 17:35 UTC; written before the pilot, no calibration cube scored).** B_W is version 3 with everything of rulings 10 and 11:

- image networks `uncond_w3_flower_s42_b64` (all 8 turns) and `uncond_w3_drive_mirror_s42_b64` (left-right turns), both at **epoch 100**, the lowest loss on the clean monitoring cubes (0.7692 and 0.5883);
- cube-mean parts `cube_mean_flower_s42.pt` and `cube_mean_drive_s42.pt` of 2026-12-22, 12 UTC (30 % field draws, dropout 0.2, context 4, 4 networks, the dataset's turns);
- calibrated denoiser, random turns, 50 steps, K = 32, clamp [-1, 1].

Development cubes, RMSE / W, mean of the four device-1 SNRs and device 2: flowers 0.833 and 0.779, HSI-Drive 0.779 and 0.767 (0.803 and 0.800 for the network trained with all turns). These cubes chose the design, so the numbers are optimistic. The pilot runs once, from the export of f1e5119; nothing of B_W is revised after it.

**Ruling 13 (the user's decision after the pilot, 2026-12-22 20:50 UTC; no D_WA, D_WR or further B_W run exists).** The pilot opened the gate on both datasets (`docs/superpowers/plans/2026-12-22-wiener-centred-diffusion-RESULTS.md`), and the user chose to go on with **five runs per method**: seeds 42 to 46 for
B_W, D_W, D_WA on both datasets and D_WR on flowers, 27 new trainings, with the cube-mean parts of the same seeds. No run is added or left out later; a training that crashes is resumed or started again with the same seed. Everything else is as in rulings 1 to 12.
Order: all trainings, arguments checked against the finished run of the same kind (`scripts/sensor/queue_wiener_diffusion.py`); epochs by the rules of rulings 8 and 9; the networks are frozen; then the test cubes are scored once, all from one export; then the report.

**Ruling 14 (are the opponents held back by their own training? 2026-12-22 21:33 UTC; nine of the 27 trainings at epoch 5 or 6, no test cube scored).** An independent check of the trainings found no mistake, but this: half of a regressor's training readings are snapshot mosaics (`p_snapshot` 0.5, as in every phase), and section 4 never scores a
regressor in snapshot mode. B_W's training involves no reading mode, so the regressors may spend half of their training on something that does not count here.

- *Probe:* D_WA on both datasets and D_WR on flowers are trained once more with seed 42 and `--sequential_only` (the snapshot half becomes sequential at the same noise levels; nothing else changes): `..._augseq_s42_b64`, `..._randseq_s42_b64`.
- *Decision, on the 64 development cubes per dataset, before any test cube:* each probe against the mixed run of the same method and seed, both with the additions of ruling 10, mean log RMSE over the four device-1 SNRs (D_WA) or over device 1 and the 15 changed sensors, half each (D_WR). If the sequential-only version is better by more than 1 % in any of the three
  comparisons, sequential-only training replaces the mixed one for D_WA (both datasets) and D_WR, five seeds each, because the opponent has to be the strong one. Otherwise the mixed recipe stays. Either way the three numbers are reported. D_W stays as it is (it is the regressor of the earlier spec).
- *A limit for the report:* the five runs of a regressor differ in their initial weights and in the order of the cubes; noise, turns and drawn sensors come from the config's seed and are the same. B_W's noise differs from run to run. The regressors' seed variance may therefore be slightly too small.
- The queue was restarted to take in the probes and to run B_W and D_W before the rest of D_WA and D_WR; the trainings that were running went on untouched.

**Ruling 15 (the result of ruling 14's probes, 2026-12-23 07:00 UTC; no network frozen, no test cube scored).** Seed 42, 64 development cubes per dataset, RMSE of the sequential-only run over the mixed run, both with the additions of ruling 10, 95 % intervals clustered by source image:

| | device 1 | changed sensors | the comparison of the rule |
|---|---|---|---|
| D_WA, HSI-Drive | 0.968 [0.957, 0.980] | 0.965 (device 2) | **3.2 % better** |
| D_WA, flowers | 0.996 [0.990, 1.002] | 1.001 [0.995, 1.008] | 0.4 % better |
| D_WR, flowers | 1.009 [1.003, 1.014] | 1.017 [1.011, 1.022] | **1.3 % worse** [1.007, 1.018] |

(Bare networks: 0.948, 1.001 and 1.018.) One comparison is above 1 %, so the rule applies: the mixed recipe did hold D_WA back on HSI-Drive, and scored as it was, section 4 would have been too kind to B_W there.

- *D_WA is trained on sequential readings only, on both datasets, five seeds* (`regress_fam_l1_{flower|drive}_spatial_augseq_s{42..46}_b64`; the probes are the runs with seed 42, eight are new). The mixed D_WA runs are not scored on test cubes; those of seeds 44 to 46 were stopped at epoch 9 (five) and 21 (one).
- *D_WR keeps the mixed recipe. This departs from the letter of ruling 14*, which would have replaced it too. Its reason was that the opponent has to be the strong one, and here the replacement is the weaker one, on device 1 and on the changed sensors. The departure can only make M3b and M4 harder for B_W.
- D_W stays as it is, as ruling 14 says.
- *What the development cubes now say about B_W* (seed 42 of each method; added 07:35 UTC with the 32 draws of the design. The first version of this paragraph used records with 8 draws, which are 1.5 % (flowers) and 3.4 % (HSI-Drive) too high for B_W on device 1, and expected a loss on HSI-Drive.) B_W over each regressor with its additions, 64 cubes, no seed variance:

| | D_W | D_WA, sequential only | D_WR |
|---|---|---|---|
| flowers, device 1 | 0.968 | 0.973 [0.960, 0.987] | 0.955 [0.942, 0.969] |
| flowers, device 2 | 0.888 | 0.887 [0.869, 0.906] | 0.907 [0.894, 0.921] |
| HSI-Drive, device 1 | 0.957 | **0.994 [0.985, 1.002]** | |
| HSI-Drive, device 2 | 0.946 | 0.986 [0.977, 0.995] | |

  The mixed D_WA would have been beaten by 3.7 % on HSI-Drive, device 1. Expected now: M3b and M4 hold; the first headline of ruling 6, which needs a win over every regressor on the training sensor on both datasets, probably fails on HSI-Drive as undecided. Nothing of B_W is changed because of this.

**Ruling 16 (the check before the freeze, 2026-12-23 15:54 UTC; all 35 runs finished, no network frozen, no test cube scored).** Three independent audits (trainings, epochs, scoring and report code) found nothing that has to change in a network, an epoch, the scoring or the statistics.

- *Checked with separate code:* the arguments in all 3,500 checkpoints; the first training step of all 35 runs replayed; no file used for training, epochs, rho, alpha or factors is in a test list; 609 losses of all 35 runs recomputed (within 1e-5), the same epoch in all 60 choices; the report's statistics on 12 made-up sets of records
  (4,220 numbers each, within 1e-13).
- *The numbers of ruling 15 are probably too kind to B_W.* They use seed 42 of every method. By the loss on the clean monitoring cubes seed 42 is the best of the five B_W runs on both datasets, the worst of the five D_WA runs on HSI-Drive (1.0 % above the mean of the others) and the second worst on flowers. Expected now for HSI-Drive, device 1: B_W over
  D_WA between 0.99 and 1.02. M4 is still expected to hold, a win there is not.
- *The report's text* now holds what the spec orders and it left out: the limit and the three numbers of ruling 14, the departure of ruling 15, the opponents against which a comparison is undecided, the statements that come out differently on the old cubes, M1, M3a and M3b without the five near classes, what the costs contain. No formula changed (b9d344c).
- *A limit found:* the 12 HSI-Drive test runs carry other scene codes than the training and monitoring runs, but their recording numbers follow directly on those runs' numbers. Training and monitoring images show no likeness between neighbouring runs (layout correlation 0.31, random pairs 0.22, inside a run 0.40), the test images were not opened for this.
- *Now:* both datasets are frozen and scored from the export of e81b33b (`frozen_p5k`); the report is made in the checkout.
