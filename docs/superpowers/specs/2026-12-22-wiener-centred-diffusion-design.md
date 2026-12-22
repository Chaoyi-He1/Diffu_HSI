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
