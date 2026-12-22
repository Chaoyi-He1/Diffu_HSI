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
