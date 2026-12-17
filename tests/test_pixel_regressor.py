"""Phase 3c (spec 2026-12-17): the regressor trained for one spatial down-sampling setting: its training item (the
interpolated classical estimate and the two-level scale map), the scale table, the trainer's arguments and resume guard,
sd_eval's DT on the same conditioning, and the paired comparison's decision rule."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main_2d_residual_fsdp as TR
from data_loader import hfd_sensor_sim as DS
from data_loader.mmse import mmse_maps
from data_loader.scenarios import interp_then_mmse, scenario_sha
from data_loader.sensor_config import default_training_fields
from model.residual_wrapper import build_residual_model
from scripts.sensor import compare_trained_regressor as CT
from scripts.sensor import make_pixel_s_table as MT
from scripts.sensor import sd_eval as SE
from scripts.sensor.scenarios_3b import SCENARIOS

NAME = 'stride_4_30'
SCEN, SNR = SCENARIOS[NAME]['scenario'], SCENARIOS[NAME]['snr_db']


def _cfg():
    return dict(default_training_fields('p' * 64), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now',
                prior_path='p')


def _table(name=NAME, m=0.03, u=0.2):
    s = SCENARIOS[name]
    return dict(scenario=s['scenario'], scenario_sha=scenario_sha(s['scenario']), snr_db=s['snr_db'], measured=[m] * 64,
                unmeasured=[u] * 64)


@pytest.fixture
def env(fake_sensor_root, synthetic_prior, tmp_path):
    prior, cfg = tmp_path / 'prior.npz', tmp_path / 'config.json'
    np.savez(prior, mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    cfg.write_text(json.dumps(_cfg()))
    return SimpleNamespace(root=fake_sensor_root, prior=str(prior), cfg=str(cfg), tmp=tmp_path)


def _ds(env, split='train', **kw):
    kw = {**dict(setting=dict(mode='sequential', snr_db=SNR), scenario=SCEN, centre='interp', s_table=_table()), **kw}
    return DS.HFDSensorSim(env.root, split, _cfg(), prior_path=env.prior, **kw)


def test_item_is_the_interpolated_estimate_with_a_two_level_scale(env):
    ds = _ds(env); it = ds[1]
    meas = it['measured'][..., 0] > 0.5
    assert meas.sum() == 16 and meas[::4, ::4].all()                                     # 16 x 16 cubes at stride 4
    want, _ = interp_then_mmse(it['y'], meas, ds.R, ds.prior, float(it['sigma']), ds.A, np.zeros(30))
    np.testing.assert_allclose(it['x0_hat'], want, atol=1e-6)
    np.testing.assert_allclose(it['s_post'][meas], 0.03, rtol=1e-6)
    np.testing.assert_allclose(it['s_post'][~meas], 0.2, rtol=1e-6)
    full, _ = mmse_maps(it['y'], None, ds.R, ds.prior, float(it['sigma']), ds.A)         # a measured pixel: its own plain MMSE
    np.testing.assert_allclose(it['x0_hat'][meas], full[meas], atol=1e-5)


def test_same_measurement_as_the_phase3b_item_and_fresh_noise_per_epoch(env):
    ds, ref = _ds(env), _ds(env, centre='mmse', s_table=None)
    np.testing.assert_array_equal(ds[2]['y'], ref[2]['y'])                               # the records pair by file and noise
    y0 = ds[2]['y']; ds.set_epoch(1)
    assert not np.array_equal(ds[2]['y'], y0)


def test_floor_applies_and_meta_names_the_setting(env):
    ds = _ds(env, s_table=_table(m=1e-5))
    assert ds[0]['s_post'].min() == pytest.approx(ds.s_floor_tr)
    e = ds.checkpoint_extra()
    assert e['centre'] == 'interp' and e['scenario_sha'] == scenario_sha(SCEN) and e['train_snr_db'] == 30.0 and e['s_table']['measured'][0] == 1e-5
    plain = DS.HFDSensorSim(env.root, 'train', _cfg(), prior_path=env.prior).checkpoint_extra()
    assert not {'centre', 'scenario_sha', 'train_snr_db', 's_table'} & set(plain)         # Phase 3 metas are unchanged


def test_interp_centre_refusals(env):
    with pytest.raises(ValueError, match='pixel pattern'):
        _ds(env, scenario=SCENARIOS['shift_1']['scenario'])
    with pytest.raises(ValueError, match='pixel pattern'):
        DS.HFDSensorSim(env.root, 'train', _cfg(), prior_path=env.prior, centre='interp')
    with pytest.raises(ValueError, match='s_table was measured for'):
        _ds(env, s_table=_table('stride_4_60'))                                          # same pattern, another SNR
    with pytest.raises(ValueError, match='s_table was measured for'):
        _ds(env, s_table=_table('stride_8_60'))
    with pytest.raises(ValueError, match="only read with centre 'interp'"):
        _ds(env, centre='mmse')


def test_residual_scale_pools_each_kind_of_pixel():
    meas = np.zeros((2, 2), bool); meas[0, 0] = True
    x = np.zeros((2, 2, 3)); c = np.zeros((2, 2, 3)); c[0, 0] = 3.0; c[~meas] = [1.0, 2.0, 4.0]
    t = MT.residual_scale([(x, c, meas), (x, np.zeros_like(c), meas)])
    np.testing.assert_allclose(t['measured'], 3.0 / np.sqrt(2)); np.testing.assert_allclose(t['unmeasured'], np.array([1, 2, 4]) / np.sqrt(2))
    with pytest.raises(ValueError, match='unmeasured'):
        MT.residual_scale([(x, c, np.ones((2, 2), bool))])


def _train_args(env, *extra, save='run'):
    return TR.get_parser().parse_args(['--mode', 'regress_fam', '--prediction_type', 'direct', '--loss_type', 'l1', '--ds', '1',
                                       '--sensor_config', env.cfg, '--data_root', env.root, '--prior', env.prior, '--device', 'cpu',
                                       '--base_channels', '16', '--batch_size', '2', '--num_workers', '0', '--num_epochs', '1',
                                       '--save_every', '1', '--val_every', '0', '--save_dir', str(env.tmp / save), *extra])


def test_scenario_arguments_are_checked(env):
    with pytest.raises(ValueError, match='go together'):
        TR.check_mode_args(_train_args(env, '--pixel_scenario', NAME))
    bad = _train_args(env, '--pixel_scenario', NAME, '--s_table', 't.json'); bad.mode, bad.loss_type = 'varhead_fam', 'nll'
    with pytest.raises(ValueError, match='go together'):
        TR.check_mode_args(bad)


def test_table_training_resume_guard_and_evaluation_end_to_end(env, monkeypatch):
    table = str(env.tmp / 's.json')
    MT.main(['--scenario', NAME, '--n_files', '4', '--num_workers', '0', '--sensor_config', env.cfg, '--data_root', env.root,
             '--prior', env.prior, '--out', table])
    t = json.load(open(table))
    assert t['scenario_sha'] == scenario_sha(SCEN) and len(t['measured']) == 64 and min(t['unmeasured']) > 0
    with pytest.raises(FileExistsError):
        MT.main(['--scenario', NAME, '--out', table])

    monkeypatch.setattr(TR, 'exclude_gate', lambda val, root: None)                      # the fake root has no gate cubes
    args = _train_args(env, '--pixel_scenario', NAME, '--s_table', table)
    parts = TR.build_everything(args, TR.NO_DIST, torch.device('cpu'))
    TR.run_epochs(args, parts, TR.NO_DIST, torch.device('cpu'))
    ckpt = str(env.tmp / 'run' / 'checkpoint_epoch_1.pth')
    meta = torch.load(ckpt, weights_only=False)['meta']
    assert meta['centre'] == 'interp' and meta['train_snr_db'] == 30.0 and meta['s_table'] == t

    with pytest.raises(ValueError, match='another --pixel_scenario'):
        TR.build_everything(_train_args(env, '--resume', ckpt, '--num_epochs', '2'), TR.NO_DIST, torch.device('cpu'))

    ev = SimpleNamespace(name='t', sensor_device='device1', mode='sequential', scenario=NAME, snr_db=None, subset='gate',
                         methods=['L_interp_plain', 'DT'], regress=None, regress_px=ckpt, varhead=None, cond=None, uncond=None, K=1,
                         pigdm_steps=2, guidance='pigdm', sensor_config=env.cfg, batch_size=2, num_workers=0, limit_files=0,
                         device='cpu', data_root=env.root, prior=env.prior, b_kernel=None, scenario_consts=None, save_draws=None)
    SE.apply_scenario_args(ev)
    models, prov = SE.check_models(ev, _cfg(), torch.device('cpu'))
    ds = DS.HFDSensorSim(env.root, 'test', _cfg(), setting=dict(mode='sequential', snr_db=30.0), prior_path=env.prior, scenario=SCEN)
    seen = {}
    real = SE.regress_forward

    def spy(model, cond):
        seen.update(cond); return real(model, cond)
    monkeypatch.setattr(SE, 'regress_forward', spy)
    loader = torch.utils.data.DataLoader(ds, batch_size=len(ds), collate_fn=ds.collate_fn)
    rec = SE.run_eval(models, ds, loader, ev, _cfg(), prov, torch.device('cpu'))
    assert set(rec['per_cube']) == {'L_interp_plain', 'DT'} and len(rec['per_cube']['DT']['rmse_pct']) == len(ds)
    assert rec['provenance']['checkpoints']['regress_px']['epoch'] == 1

    same = DS.HFDSensorSim(env.root, 'test', _cfg(), setting=dict(mode='sequential', snr_db=30.0), prior_path=env.prior, scenario=SCEN,
                           centre='interp', s_table=t)
    b = DS.sensor_collate_fn([same[i] for i in range(len(same))])                        # evaluation conditioning = training item
    torch.testing.assert_close(seen['x0_hat'], b['x0_hat']); torch.testing.assert_close(seen['s_post'], b['s_post'])

    ev.scenario, ev.snr_db = 'stride_4_60', 60.0
    with pytest.raises(ValueError, match='scenario_sha|train_snr_db'):
        SE.check_models(ev, _cfg(), torch.device('cpu'))
    ev.scenario, ev.snr_db, ev.methods, ev.regress = NAME, 30.0, ['D'], ckpt
    with pytest.raises(ValueError, match='pass it as --regress_px'):
        SE.check_models(ev, _cfg(), torch.device('cpu'))


def _rec(name, per_cube, files, sha='s', sigma=0.1):
    return dict(name=name, files=files, setting=dict(scenario_sha=sha, sigma=sigma), per_cube=per_cube,
                provenance=dict(checkpoints=dict(regress_px=dict(path='p', epoch=3, sha256='h'))))


def test_comparison_pairs_by_file_and_applies_the_rule():
    files = [f'MatFlower60/Train/P023/{i}_1.mat' for i in range(8)]
    rng = np.random.default_rng(0); base = 3 + rng.random(8)
    b = _rec('b', dict(B=dict(mean_rmse_pct=list(base + .1)), Bp=dict(mean_rmse_pct=list(base))), files)
    order = list(reversed(range(8))); gate = [files[i] for i in order] + ['MatFlower60/Train/P024/9_1.mat']

    def dt(delta):
        return _rec('dt', dict(DT=dict(rmse_pct=[base[i] + delta + 0.01 * (i % 2) for i in order] + [99.0]),
                               L_interp_plain=dict(mean_rmse_pct=[base[i] + 1 for i in order] + [99.0])), gate)
    main = _rec('m', dict(D=dict(rmse_pct=[20.0] * 9)), gate)
    r = CT.compare(NAME, dt(-1.0), b, main)
    assert r['better'] == 'regression' and r['DT_vs_Bp']['diff'] == pytest.approx(-0.995) and r['DT_vs_Bp']['wins'] == 8
    assert r['means']['D'] == 20.0 and r['DT_vs_interp']['diff'] == pytest.approx(-1.995)
    assert CT.compare(NAME, dt(+1.0), b, main)['better'] == 'diffusion'
    assert CT.decide(dict(diff=-0.1, se=0.06)) == 'tie'
    with pytest.raises(ValueError, match='different settings'):
        CT.compare(NAME, dt(0.0), b, _rec('m', dict(D=dict(rmse_pct=[20.0] * 9)), gate, sha='other'))
