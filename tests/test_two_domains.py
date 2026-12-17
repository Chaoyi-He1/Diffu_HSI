"""Phase 3d (spec 2026-12-17 two-dataset): the HSI-Drive domain (runs, bands, clipped patches, lists, pooled prior), training
on a file list, and the pre-registered decisions."""
import json
import os

import numpy as np
import pytest
import scipy.io as sio
import torch

import main_2d_residual_fsdp as TR
from data_loader.hfd_sensor_sim import HFDSensorSim
from data_loader.sensor_config import check_prior_file, default_training_fields, load_config, load_file_lists, training_sha
from data_loader.warmstart_paths import file_sha256
from scripts.paired_stats import source_image
from scripts.sensor import compare_two_domains as C2
from scripts.sensor import make_drive_domain as MD


def test_runs_are_consecutive_numbers_of_one_scene_code():
    names = [f'nf4121_{i:03d}_MF.mat' for i in (31, 32, 33, 40)] + ['nf4122_034_MF.mat']
    assert [(c, len(n)) for c, n in MD.recording_runs(names)] == [('nf4121', 3), ('nf4121', 1), ('nf4122', 1)]


def test_bands_are_placed_by_index_and_clipped_patches_are_dropped():
    x = np.arange(25, dtype=np.float32)[:, None, None] * np.ones((1, 64, 64), np.float32)
    b = MD.to_31_bands(x)
    assert b.shape == (64, 64, 31); np.testing.assert_allclose(b[5, 7], np.linspace(0, 24, 31), atol=1e-5)
    img = np.random.default_rng(0).uniform(10, 1000, (25, 216, 409)); img[:, :100, :200] = 4095.0
    pos = [k for k, _ in MD.patches(img)]
    assert 0 not in pos and 6 * 14 + 13 in pos and len(pos) < 98


def test_cycle_pick_spreads_over_runs_and_images():
    by = {r: {f'i{j}': [f'r{r}i{j}p{k}' for k in range(5)] for j in range(3)} for r in range(4)}
    got = MD.cycle_pick(by, 12, np.random.default_rng(0))
    assert len(set(got)) == 12 and {g[:4] for g in got} == {f'r{r}i{j}' for r in range(4) for j in range(3)}
    with pytest.raises(ValueError, match='only'):
        MD.cycle_pick(by, 61, np.random.default_rng(0))


@pytest.fixture
def domain(fake_sensor_root, synthetic_prior, tmp_path, monkeypatch):
    """A 6-run miniature HSI-Drive next to the fake flower root."""
    rng = np.random.default_rng(1)
    cubes = tmp_path / 'v1' / 'cubes_float32'; cubes.mkdir(parents=True)
    for run in range(6):
        for i in range(2):
            sio.savemat(cubes / f'nf{run:04d}_{10 * run + i:03d}_MF_TC_N_fl32.mat',
                        {'cube_fl32': rng.uniform(10, 2000, (25, 80, 90)).astype(np.float32)})
    prior, cfg = tmp_path / 'prior.npz', tmp_path / 'config.json'
    np.savez(prior, mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    cfg.write_text(json.dumps(dict(default_training_fields(file_sha256(prior)), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30,
                                   n_files_P_y=1, created='now', prior_path=str(prior))))
    from scripts.sensor import fit_b_kernel as FK
    monkeypatch.setattr(FK, 'calibration_files', lambda *a, **k: [])
    MD.main(['--drive_root', str(tmp_path / 'v1'), '--patch_root', str(tmp_path / 'patches'), '--data_root', fake_sensor_root,
             '--prior', str(prior), '--config', str(cfg), '--lists_dir', str(tmp_path), '--prior_dir', str(tmp_path),
             '--counts', '{"train": 20, "val": 6, "calibration": 3, "test": 4}', '--run_split', '2', '1', '--n_prior_files', '4'])
    return tmp_path, fake_sensor_root


def test_domain_files_split_by_run_and_the_prior_is_pooled(domain):
    tmp, root = domain
    L, info = load_file_lists(str(tmp / 'lists_drive.json'), root)
    assert {k: len(v) for k, v in L.items()} == dict(train=20, val=6, calibration=3, test=4) and info['name'] == 'drive'
    runs = {k: {source_image(f) for f in v} for k, v in L.items()}
    assert not runs['train'] & (runs['val'] | runs['test'] | runs['calibration']) and not runs['test'] & (runs['val'] | runs['calibration'])
    assert len(runs['test']) == 2 and not set(L['val']) & set(L['calibration'])
    M, _ = load_file_lists(str(tmp / 'lists_flower_drive.json'), root)
    assert set(L['train']) < set(M['train']) and len(M['train']) > 20
    d, m = np.load(tmp / 'linear_prior_drive.npz'), np.load(tmp / 'linear_prior_flower_drive.npz')
    ds = HFDSensorSim(root, 'train', load_config(str(tmp / 'config_drive.json')), prior_path=str(tmp / 'linear_prior_drive.npz'))
    mu_f = 2 * m['mu'] - d['mu']; n = int(d['n_fit_pixels'])
    from scripts.fit_linear_prior import fit_prior
    ff = fit_prior([f for f in M['train'] if f not in set(L['train'])], ds.R, n_files=n // 256)
    np.testing.assert_allclose(mu_f, ff['mu'], atol=1e-12)
    rng = np.random.default_rng(0)               # the pooled covariance formula, against numpy on explicit samples
    a, b = rng.normal(size=(50, 3)), rng.normal(size=(50, 3)) * 2 + 1
    dm = (a.mean(0) - b.mean(0)) / 2
    np.testing.assert_allclose((49 * (np.cov(a.T) + np.cov(b.T)) + 100 * np.outer(dm, dm)) / 99, np.cov(np.concatenate([a, b]).T))
    c = load_config(str(tmp / 'config_drive.json'))
    check_prior_file(c, str(tmp / 'linear_prior_drive.npz'))
    with pytest.raises(ValueError, match='is not the sensor config'):
        check_prior_file(c, str(tmp / 'linear_prior_flower_drive.npz'))
    assert c['P_y'] == 50.0 and training_sha(c) != training_sha(load_config(str(tmp / 'config_flower_drive.json')))


def test_lists_that_leak_are_refused(tmp_path):
    p = tmp_path / 'l.json'; p.write_text(json.dumps(dict(name='x', train=['a', 'b'], val=['c'], calibration=[], test=['b'])))
    with pytest.raises(ValueError, match='test files are also in train'):
        load_file_lists(str(p), str(tmp_path))
    p.write_text(json.dumps(dict(name='x', train=['a'], val=['c'], calibration=[], test=['b'])))
    with pytest.raises(ValueError, match='gate files'):
        load_file_lists(str(p), str(tmp_path), verify_gate=['c'])


def test_training_on_a_file_list(domain):
    tmp, root = domain
    common = ['--ds', '1', '--sensor_config', str(tmp / 'config_drive.json'), '--data_root', root, '--prior', str(tmp / 'linear_prior_drive.npz'),
              '--device', 'cpu', '--base_channels', '16', '--batch_size', '4', '--num_workers', '0', '--num_epochs', '1', '--save_every', '1',
              '--val_every', '1', '--save_dir', str(tmp / 'run')]
    args = TR.get_parser().parse_args(['--mode', 'uncond', '--prediction_type', 'x0', '--limit_files', '8', '--file_lists',
                                       str(tmp / 'lists_drive.json')] + common)
    TR.check_mode_args(args)
    train, val = TR.make_datasets(args)
    assert len(train) == 8 and len(val) == 6 and train[0]['x'].shape == (64, 64, 64) and 'patches' in train.img_list[0]
    assert train.checkpoint_extra()['file_lists']['name'] == 'drive'
    bad = TR.get_parser().parse_args(['--mode', 'uncond', '--prediction_type', 'x0', '--file_lists', str(tmp / 'lists_drive.json')] + common
                                     + ['--prior', str(tmp / 'prior.npz')])
    with pytest.raises(ValueError, match='is not the sensor config'):
        TR.make_datasets(bad)
    with pytest.raises(ValueError, match='file_lists'):
        TR.check_resume_scenario(dict(meta={}), train)


def _world(d_mix, bp_mix, noise=0.01):
    """Records in which the specialists have RMSE 2 (D) and 2 (B+) and the models for both d_mix and bp_mix times that."""
    rng = np.random.default_rng(0)
    files = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}
    hard = {d: np.exp(rng.normal(0, 0.3, 48)) for d in 'FV'}

    def load(name):
        known = {v[i]: ('F', 'F', i) for v in C2.SPEC_F.values() for i in (0, 1)}
        m, dom, i = known[name] if name in known else (name.split('_')[1], name.split('_')[3], 0 if name.endswith('main') else 1)
        f = 1.0 if m == dom else 3.0 if m == 'F' else (d_mix, bp_mix)[i]
        v = (2 * f * hard[dom] * np.exp(rng.normal(0, noise, 48))).tolist()
        pc = dict(L=dict(rmse_pct=v), D=dict(rmse_pct=v)) if i == 0 else dict(B=dict(mean_rmse_pct=v), Bp=dict(mean_rmse_pct=v))
        return dict(name=name, files=files[dom], setting=dict(sigma=0.1), per_cube=pc, means=dict(Bp=dict(crps=1.0, cov90=0.9)))
    return load


def test_decisions_follow_the_spec():
    r = C2.compare(_world(1.0, 1.0))
    assert r['Q1_answer'] == 'yes' and {p['verdict'] for p in r['Q1'].values()} == {'yes', 'reported only'}
    assert r['cross']['V_device1_30']['D']['ratio'] == pytest.approx(3, rel=0.02) and len(r['Q1']) == 10
    r = C2.compare(_world(1.3, 1.0))              # the regressor loses 30 %, the prior nothing: diffusion gains
    assert r['Q1_answer'] == 'no' and {p['verdict'] for p in r['Q2'].values()} == {'diffusion gains'}
    assert {p['verdict'] for p in r['Q3'].values()} == {'diffusion'} and r['Q2']['F']['ratio'] == pytest.approx(1 / 1.3, rel=0.02)
    r = C2.compare(_world(1.0, 1.2))
    assert {p['verdict'] for p in r['Q2'].values()} == {'regression gains'} and r['Q1_answer'] == 'yes'
    assert C2.q1(dict(log=0.04, se=0.02)) == 'undecided'
