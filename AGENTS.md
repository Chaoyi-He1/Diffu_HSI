# AGENTS.md

Hyperspectral reconstruction from a poor 30-state electrochromic sensor, with diffusion priors versus regression.
**Read `docs/HANDOFF.md` first** (written in Chinese): what was done in every phase, the conclusions so far, the known
problems, where data / checkpoints / results live, and the suggested next steps. This file only carries the rules an
agent must not break.

## Talking to the user

- The user (Chaoyi) communicates in Chinese: reply in Chinese. Code, comments, commit messages, specs and result notes are English.
- Lead with the conclusion, then expand. Explain terms when the reader may not know the project. Report failed
  predictions, weak baselines and your own design mistakes plainly.

## Hard rules

- This repository is **public**. Never commit server addresses, ports, account names, tokens or keys.
- **Never share a GPU with the user's other project `dm_snn`.** Check `nvidia-smi` before launching anything; if a GPU is in use, wait.
- **Ask before deleting** checkpoints, datasets or other large files.
- **Push to `master` only when the user says so.** Work on a branch. `origin` is HTTPS without credentials; push with
  `git push git@github.com:Chaoyi-He1/Diffu_HSI.git <branch>`. The default branch is `master` (there is no `main`).
- **Pre-register before you run.** Write the method, data, metrics, thresholds and predictions into a spec under
  `docs/superpowers/specs/` and commit it before any result on the test cubes exists. Later changes are recorded as rulings.
- **Test-set discipline.** Fit, tune and select only on calibration / monitoring cubes
  (`scripts/sensor/fit_b_kernel.py::calibration_files()` gives cubes that share no source image with the test subset).
  Statistics are paired and clustered by source image (`scripts/paired_stats.py`).
- **Records are never overwritten** (`scripts/sensor/sd_eval.py` refuses an existing name) and **a verdict is taken once**
  (`scripts/sensor/sd_verdict.py` refuses an existing file). To regenerate a verdict, keep a byte-identical copy of the old one first.
- **Never modify `results/residual_warmstart/linear_prior_R1.npz`** (its sha is stored in every checkpoint and config).
- Do not change the HFD loader's file cap and split, the legacy wavelength axis, or the column normalisation of the
  response matrices: these are the user's decisions (`docs/HANDOFF.md` §1).

## Environment

- Python: the conda env `hsi` (Python 3.10, torch 2.8). On the original server the interpreter is
  `/home/grads/c/chaoyi_he/Desktop/conda/envs/hsi/bin/python`; the package list is `docs/handoff/hsi_env_pip_freeze.list`.
- Paths are overridable: `HFD_DATA_ROOT` (dataset), `RESIDUAL_WARMSTART_RESULTS` (results root), `PILOT_PY` (interpreter for
  `scripts/pilot/launch_run.sh`). See `docs/HANDOFF.md` §2 for both machines.
- `results/` is git-ignored except `results/residual_warmstart/sensor/` (force-added): new record files need `git add -f`.
  `*.txt` and `*.log` are ignored too.

## Commands

```bash
# tests: CPU, about 12 minutes in one process, 1,103 passed on 2026-12-26 (dataset-marked tests skip when the HFD data is absent);
# tests/test_eval_harness.py::test_yswap_one_step_defaults_and_refuses_the_results_tree fails since before Phase 6 and was deselected
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m pytest tests -q -p no:cacheprovider
```

Training, evaluation, verdict and page-build commands are in `docs/HANDOFF.md` §8. Run long evaluation queues from a
frozen export of the tree (`git archive <commit> | tar -x -C <dir>`, plus a `GIT_HEAD` file holding the commit) so later
commits cannot change a queue midway.

## Where the truth is

- Numbers: the result notes `docs/superpowers/plans/*-RESULTS.md` and the records under `results/residual_warmstart/sensor/`.
- The root `README.md` and `train_eval/README.md` are stale; trust the code and the notes.
- Active pipeline: `main_2d_residual_fsdp.py`, `model/{residual_wrapper,guidance,posterior_draw,diffusion_trainer}.py`,
  `data_loader/{sensor_*,mmse,scenarios,hfd_sensor_sim}.py`, `scripts/sensor/`. Everything else is legacy.
