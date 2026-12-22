"""The two scripts of Phase 5 that write their result once: the epoch rule (select_epoch_clean.py) and the pilot (pilot_wiener_diffusion.py)."""
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_loader.sensor_config import default_training_fields, load_config, training_sha
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from model.cube_mean_regressor import CubeMeanRegressor
from model.residual_wrapper import build_residual_model
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import p5_networks
from scripts.sensor import pilot_wiener_diffusion as P
from scripts.sensor import select_epoch_clean as SEL

CPU = torch.device('cpu')


@pytest.fixture(scope='module')
def data(fake_sensor_root, synthetic_prior, tmp_path_factory):
    """(data root, config, spatial prior, cubes) of the small fake data set."""
    tmp = tmp_path_factory.mktemp('p5e'); np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    MS.main(['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'), '--out', str(tmp / 'w.npz'), '--config_out', str(tmp / 'cw.json')])
    WD.load_field(str(tmp / 'w.npz'), CPU, first=True)
    files = [os.path.relpath(f, fake_sensor_root) for f in sorted(glob.glob(os.path.join(fake_sensor_root, 'MatFlower60', 'Train', 'P02[23]', '*_1.mat')))[:4]]
    return fake_sensor_root, str(tmp / 'cw.json'), str(tmp / 'w.npz'), files


@pytest.fixture
def runs(data, tmp_path, monkeypatch):
    """A regressor run with 3 checkpoints of growing error and a cube-mean part; every path is redirected into tmp_path."""
    root, cfg, prior, files = data
    monkeypatch.setattr(SEL.N, 'spatial', lambda dom: (cfg, prior if dom == 'F' else cfg)); monkeypatch.setattr(SEL.DEV, 'clean_files', lambda dom, root=None: files)
    monkeypatch.setattr(SEL, 'run_dir', lambda run: str(tmp_path / run)); monkeypatch.setattr(p5_networks, 'manifest_path', lambda dom: str(tmp_path / f'frozen_{dom}.json'))
    monkeypatch.setattr(SEL, 'regressor_file', lambda dom, kind, seed: str(tmp_path / f'part_{kind}_{seed}.pt'))
    real = torch.utils.data.DataLoader; monkeypatch.setattr(torch.utils.data, 'DataLoader', lambda ds, batch_size, num_workers, collate_fn: real(ds, batch_size=batch_size, collate_fn=collate_fn))
    base = training_sha(load_config(cfg)); (tmp_path / 'reg').mkdir(); torch.manual_seed(0); net = build_residual_model('regress_fam', 8); sd = {k: v.clone() for k, v in net.state_dict().items()}
    for e, size in ((1, 0.5), (2, 0.0), (3, 1.0)):                                       # the last layer's bias: epoch 2 is W
        last = [k for k in sd if k.endswith('bias')][-1]; s = {k: torch.zeros_like(v) if k.startswith(last.rsplit('.', 1)[0]) else v for k, v in sd.items()}; s[last] = torch.full_like(sd[last], size)
        torch.save(dict(meta=dict(mode='regress_fam', base_channels=8, prior_sha256=file_sha256(prior), sensor_device='device1', sensor_config_sha=base, args=dict(seed=42, loss_type='l1')), model_state_dict=s),
                   tmp_path / 'reg' / f'checkpoint_epoch_{e}.pth')
    part = CubeMeanRegressor(SEL.field_of('F', CPU), 2, 8, 1); torch.save(dict(part.state(), dom='F', seed=42, prior_sha256=file_sha256(prior)), tmp_path / 'part_device1_42.pt')
    return SimpleNamespace(tmp=tmp_path, args=['--dom', 'F', '--runs', 'reg', '--device', 'cpu', '--data_root', root, '--epochs', '3'], part=part, files=files, root=root)


def test_the_epoch_rule_takes_the_lowest_loss_once(runs):
    SEL.main(runs.args); r = json.load(open(runs.tmp / 'reg' / 'epoch_clean.json'))
    assert SEL.selected('reg') == 2 and r['loss']['2'] < r['loss']['1'] < r['loss']['3'] and r['dom'] == 'F' and r['files'] == runs.files and r['cube_mean'] is None
    with pytest.raises(FileExistsError):
        SEL.main(runs.args)
    with pytest.raises(FileNotFoundError):
        SEL.selected('reg', 'x')
    (runs.tmp / 'other').mkdir(); os.link(runs.tmp / 'reg' / 'epoch_clean.json', runs.tmp / 'other' / 'epoch_clean.json')
    with pytest.raises(ValueError, match='belongs to reg, not to other'):
        SEL.selected('other')


def test_the_part_takes_the_constant_error_away(runs):
    """The network's error is the same everywhere in a band up to its SD map, so with W's own cube mean put back little of it is left."""
    SEL.main(runs.args); SEL.main(runs.args + ['--with_part']); a, b = (json.load(open(runs.tmp / 'reg' / f)) for f in ('epoch_clean.json', 'epoch_clean_cm.json'))
    sha = file_sha256(str(runs.tmp / 'part_device1_42.pt')); assert SEL.selected('reg', sha) == b['epoch'] and b['cube_mean']['sha256'] == sha
    with pytest.raises(ValueError, match='chosen with the cube-mean file'):
        SEL.selected('reg', 'another part')
    assert b['loss']['3'] - b['loss']['2'] < 0.2 * (a['loss']['3'] - a['loss']['2'])


def test_part_means_read_every_item_with_its_own_sensor(runs, data):
    """The untrained part returns W's cube mean, which the data set computes for the drawn sensor on its own."""
    root, cfg, prior, files = data; ds = SEL.HFDSensorSim(root, 'train', load_config(cfg), prior_path=prior, random_sensor=True); ds.img_list = [os.path.join(root, f) for f in files] * 4; seen = set()
    for k in (0, 1, 2):
        ds.set_epoch(k); b = ds.collate_fn([ds[i] for i in range(4, 12)]); m = SEL.part_means(runs.part, ds, 4, b, CPU)
        for i in range(8):
            snap, drawn = bool(b['snapshot'][i]), ds.draw_matrix(4 + i, 'sequential'); seen.add((snap, drawn is None))
            assert torch.isnan(m[i]).all() if snap else torch.allclose(m[i], b['x0_hat'][i].double().mean((1, 2)), atol=1e-5)
    assert {(False, True), (False, False)} <= seen


def test_runs_of_another_dataset_or_after_the_freeze_are_refused(runs):
    with pytest.raises(ValueError, match='another prior'):
        SEL.main(['--dom', 'V'] + runs.args[2:])
    assert not glob.glob(str(runs.tmp / 'reg' / 'epoch*')); (runs.tmp / 'frozen_F.json').write_text('{}')
    with pytest.raises(FileExistsError, match='frozen'):
        SEL.main(runs.args)


# ------------------------------------------------------------------------------------------------ the pilot
@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """main() with stubbed networks and scores: 12 cubes per dataset; the diffusion prior is better than W on flowers only."""
    files = {d: [f'{d}/run{i % 6}/{i}_1.mat' for i in range(12)] for d in 'FV'}; scored, rng = [], np.random.default_rng(0)
    old = dict(per_cube={d: dict(files=f, log_rmse={f'{k}_{a}_{q}': [rng.normal(0.3, 0.05, 12).tolist()] for k in ('Bp', 'Bf') for a, q in P.SETTINGS}) for d, f in files.items()})
    (tmp_path / 'w1.json').write_text(json.dumps(old)); monkeypatch.setattr(P, 'W1', str(tmp_path / 'w1.json')); state = SimpleNamespace(out=str(tmp_path / 'p5.json'), scored=scored, stop=None, sha='a')

    def load_all(dom, old, device, root):
        assert not scored                                                                # both datasets are loaded before the first score
        log = old['per_cube'][dom]['log_rmse']
        return SimpleNamespace(cfg=dom, prior='', files=files[dom], field=None, trainer=None, nets=None, regs={f'D_W:{s}': None for s in (42, 43, 44)}, mix=None, sha=dict(x=state.sha), rho=[], old=log)

    def score(ds, *_):
        if len(scored) == state.stop:
            raise KeyboardInterrupt
        scored.append((ds.dom, ds.snr)); g = np.random.default_rng([ord(ds.dom), int(ds.snr)]); near = lambda m: np.exp(m + g.normal(0, 0.02, 12))
        r = dict(W=near(0), W_mix=near(0.01), B_W=near(-0.2 if ds.dom == 'F' else 0.0), B_W_plain_mean=near(-0.1), **{f'D_W:{s}': near(-0.05) for s in (42, 43, 44)})
        return r, dict(W=dict(crps=[1.0, 2.0]), B_W=dict(crps=[1.0]))
    monkeypatch.setattr(P, 'load_all', load_all); monkeypatch.setattr(P, 'score_setting', score); monkeypatch.setattr(P, 'load_config', lambda c: c)
    monkeypatch.setattr(P, 'HFDSensorSim', lambda root, split, cfg, device, setting, prior_path: SimpleNamespace(dom=cfg, snr=setting['snr_db'] + (0.5 if device == 'device2' else 0)))
    state.run = lambda: P.main(['--device', 'cpu', '--out', state.out]); return state


def test_the_pilot_is_judged_once_and_says_nothing_about_the_regressor(pilot):
    pilot.run(); r = json.load(open(pilot.out)); assert r['gate'] == ['F'] and len(pilot.scored) == 10 and not os.path.exists(pilot.out + '.partial')
    assert r['against_W']['F_B_W_mean_of_4_snrs']['verdict'] == 'B_W' and r['networks']['V'] == dict(x='a') and set(r['geometric_mean_rmse']['F_device1_60']) == {'W', 'W_mix', 'B_W', 'B_W_plain_mean', 'D_W', 'Bp', 'Bf'}
    e = r['against_D_W']['F_B_W_mean_of_4_snrs']; assert e['verdict'] == P.NO_VERDICT and 0.8 < e['ratio'] < 0.9 and r['against_D_W']['F_W_device1_60']['verdict'] in ('W', 'D_W', 'undecided')
    assert e['df'] != r['against_W']['F_B_W_mean_of_4_snrs']['df']
    with pytest.raises(FileExistsError):
        pilot.run()


def test_a_pilot_that_was_cut_off_goes_on_with_the_same_files_only(pilot):
    pilot.stop = 7
    with pytest.raises(KeyboardInterrupt):
        pilot.run()
    first = json.load(open(pilot.out + '.partial')); assert len(first['scores']) == 7 and not os.path.exists(pilot.out)
    pilot.scored.clear(); pilot.stop = None; pilot.sha = 'b'
    with pytest.raises(ValueError, match='ruling'):
        pilot.run()
    pilot.sha = 'a'; pilot.run(); r = json.load(open(pilot.out)); assert len(pilot.scored) == 3
    assert r['per_cube']['F']['log_rmse']['W_device1_60'][0] == first['scores']['F_device1_60']['log_rmse']['W']


def test_missing_inputs_are_found_before_anything_is_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(P.N, 'spatial', lambda dom: (str(tmp_path / 'c'), str(tmp_path / 'w'))); (tmp_path / 'w').write_text('x')
    old = dict(per_cube=dict(F=dict(files=['a.mat'], log_rmse={f'{k}_{d}_{q}': [[0.0]] for k in ('Bp', 'Bf') for d, q in P.SETTINGS})))
    with pytest.raises(ValueError, match='a.mat'):
        P.load_all('F', old, CPU, str(tmp_path))
    (tmp_path / 'a.mat').write_text(''); del old['per_cube']['F']['log_rmse']['Bf_device2_30']
    with pytest.raises(ValueError, match='Bf_device2_30'):
        P.load_all('F', old, CPU, str(tmp_path))


def test_rho_comes_from_other_runs_than_the_scored_cubes(monkeypatch):
    clean = [f'V/run{r}/{i}_1.mat' for r in range(8) for i in range(40)]; files = [f'V/run{r}/{i}_1.mat' for r in range(6) for i in range(50, 60)]
    monkeypatch.setattr(P.DEV, 'clean_files', lambda dom, root=None: clean); (a, fa), (b, fb) = P.rho_sets('V', files)
    assert (a ^ b).all() and P.rho_sets('F', files)[0][1] == clean
    for mask, fs in ((a, fa), (b, fb)):
        assert fs and not {P.source_image(f) for f, m in zip(files, mask) if m} & {P.source_image(f) for f in fs}
