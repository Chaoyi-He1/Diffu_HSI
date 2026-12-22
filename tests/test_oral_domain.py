"""Phase 4 (spec 2026-12-21 oral-dataset): person groups, folds, band resampling, the built domain, the analysis and the queue."""
import json
import os
import re

import numpy as np
import pytest
import scipy.io as sio

from data_loader import mixture_mmse as MX
from data_loader.hfd_sensor_sim import HFDSensorSim
from data_loader.linear_estimate import load_prior
from data_loader.sensor_config import check_prior_file, default_training_fields, load_config, load_file_lists
from data_loader.warmstart_paths import file_sha256
from scripts.paired_stats import source_image
from scripts.sensor import compare_oral_domain as CO
from scripts.sensor import make_oral_domain as MO
from scripts.sensor import queue_oral_domain as QO
from scripts.sensor.compare_two_domains import SETTINGS

WL = np.linspace(397, 1004, 204)


def _rec(date, bp0='', bp1='', ox0='', ox1='', wl=WL, lens='<fixed>'):
    return {MO.DATE: date, MO.VITALS[0]: bp0, MO.VITALS[1]: ox0, MO.VITALS[2]: bp1, MO.VITALS[3]: ox1,
            'Center wavelengths': ' '.join(f'{w:.3f}' for w in wl), 'Objective lens': lens}


def test_metadata_file_is_parsed(tmp_path):
    p = tmp_path / 'm.txt'
    p.write_text('aa_front_1.tif:\n\tCenter wavelengths:\n\t\t 400.0 410.0\n\t\t 420.0\n\tSpectral camera: X (Y: Z).\n\nbb_top.tif:\n\tNote: n\n')
    m = MO.parse_metadata(str(p))
    assert m == {'aa_front_1.tif': {'Center wavelengths': '400.0 410.0 420.0', 'Spectral camera': 'X (Y: Z).'}, 'bb_top.tif': {'Note': 'n'}}
    assert MO.n_bands(m['aa_front_1.tif']) == 3


def test_doubtful_sessions_are_merged():
    m = dict(a1=_rec('d1', '120/80, 60', '118/79, 61'), a2=_rec('d1', '120/80, 60', '118/79, 61'), b=_rec('d1', '130/85, 70', '131/84, 72'),
             c=_rec('d2', '125/70, 65', '124/71, 66'), d=_rec('d2', '', ''),                     # d2: one session without a record
             e=_rec('d3', '110/70, 55', '111/71, 56'), f=_rec('d4', '140/90, 80', '110/70, 55'),  # f ends with e's first value
             g=_rec('d5', '115/75, 58', '-', ox0='98%'), h=_rec('d6', '116/76, 59', '117/77, 57', ox0='98%'))   # saturation alone does not link
    assert MO.session_groups(m) == [['a1', 'a2'], ['b'], ['c', 'd'], ['e', 'f'], ['g'], ['h']]


def test_every_group_is_tested_once_and_folds_do_not_overlap():
    sizes = [8, 10, 28, 6, 11, 10, 17, 7, 10, 15, 19, 10, 4]
    F = MO.make_folds(sizes, np.random.default_rng(0))
    assert sorted(g for f in F for g in f['test']) == list(range(13)) and [len(f['monitor']) for f in F] == [2, 2, 2]
    for f in F:
        assert sorted(f['test'] + f['monitor'] + f['train']) == list(range(13)) and len(f['test']) in (4, 5)
    assert F == MO.make_folds(sizes, np.random.default_rng(0)) != MO.make_folds(sizes, np.random.default_rng(1))


def test_bands_are_resampled_by_wavelength():
    W = MO.band_matrix(WL)
    assert W.shape == (31, 204) and np.allclose(W.sum(1), 1) and (W >= 0).all()
    np.testing.assert_allclose(W @ WL, MO.AXIS, atol=0.2)                    # a linear spectrum is read at the axis values
    half = (MO.AXIS[1] - MO.AXIS[0]) / 2
    for w, c in zip(W, MO.AXIS):
        assert np.all(np.abs(WL[w > 0] - c) <= half + (WL[1] - WL[0]) / 2 + 1e-9)
    with pytest.raises(ValueError, match='the axis needs'):
        MO.band_matrix(np.linspace(500, 1000, 100))


def test_patch_rules():
    assert MO.positions(512).tolist() == list(range(0, 449, 32)) and MO.positions(64).tolist() == [0] and len(MO.positions(63)) == 0
    p = MO.positions(141)
    assert p[0] == 0 and p[-1] == 77 and np.diff(p).max() <= 32
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 1, 64)[None, :, None] * np.ones((31, 1, 64))
    assert MO.noise_level(ramp + rng.normal(0, 0.02, ramp.shape)) == pytest.approx(0.02, rel=0.05)
    assert MO.keep(ramp * 0.5, ramp * 0.5 + rng.normal(0, 0.002, ramp.shape)) and not MO.keep(ramp * 0.5, ramp * 0.1 + rng.normal(0, 0.002, ramp.shape))
    raw = ramp * 0.5; raw[:, :2] = 1.0
    assert not MO.keep(raw, ramp * 0.5) and not MO.keep(ramp * 0, ramp * 0)


def test_pooled_moments_are_those_of_the_union():
    rng = np.random.default_rng(0)
    xs = [rng.normal(size=(50, 3)) * (i + 1) + i for i in range(3)]
    p = MO.pooled_moments([dict(mu=x.mean(0), C=np.cov(x.T), n_fit_files=2, n_fit_pixels=50) for x in xs])
    np.testing.assert_allclose(p['mu'], np.concatenate(xs).mean(0)); np.testing.assert_allclose(p['C'], np.cov(np.concatenate(xs).T))
    assert p['n_fit_pixels'] == 150
    with pytest.raises(ValueError, match='differ in size'):
        MO.pooled_moments([dict(mu=0, C=0, n_fit_pixels=1), dict(mu=0, C=0, n_fit_pixels=2)])


@pytest.fixture
def domain(fake_sensor_root, synthetic_prior, small_R, tmp_path):
    """A miniature ODSI-DB: 7 groups of 2 images, one Nuance and one fisheye image, next to a fake flower + HSI-Drive domain."""
    import tifffile
    from scripts.fit_linear_prior import fit_prior
    from data_loader.HFD_dataset import HFD_data
    from data_loader.sensor_model import load_sensor
    rng = np.random.default_rng(1)
    root = tmp_path / 'odsi'; (root / 'specim').mkdir(parents=True); (root / 'download').mkdir()
    meta = {}
    for g in range(7):
        for i in range(2):
            n = f'{g}{i}abcdef_front_{i + 1}.tif'
            meta[n] = _rec(f'2018/01/0{g + 1}', f'12{g}/80, 60', f'11{g}/80, 61')
            base = np.linspace(0.1, 0.8, 100)[None, :, None] * (1 + 0.3 * np.sin(np.arange(204) / (20 + g)))[:, None, None]
            x = np.clip(base * np.ones((1, 1, 130)) + rng.normal(0, 0.001, (204, 100, 130)), 0, 0.99)
            with tifffile.TiffWriter(root / 'specim' / n) as t:
                t.write(np.zeros((100, 130, 3), np.uint8), photometric='rgb')
                for b in range(204):
                    t.write((x[b] * 65535).astype(np.uint16), photometric='minisblack', contiguous=False,
                            extratags=[(65000, 'f', 204, [float(v) for v in WL], True)] if b == 0 else [])
    meta['nn_face_1.tif'] = _rec('2018/01/01', wl=np.linspace(450, 950, 51)); meta['ff_wide_1.tif'] = _rec('2018/01/02', lens='fisheye lens')
    meta[MO.DUPLICATES[0]] = _rec('2018/01/03')           # none of the three is read: their files do not exist
    with open(root / 'download' / 'dataset-metadatas.txt', 'w') as f:
        for n, r in meta.items():
            f.write(f'{n}:\n' + ''.join(f'\t{k}: {v}\n' for k, v in r.items()))
    prior, cfg = tmp_path / 'prior.npz', tmp_path / 'config.json'
    R = load_sensor('device1', fake_sensor_root)['R']
    np.savez(prior, mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7, R=R)
    mk = lambda p: dict(default_training_fields(file_sha256(str(p))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now',
                        prior_path=str(p))
    cfg.write_text(json.dumps(mk(prior)))
    fl = [os.path.relpath(f, fake_sensor_root) for f in HFD_data(fake_sensor_root, train_mode='image', split='train', data_format='image', R_n=1).img_list]
    drive = [f'../drive{i}.mat' for i in range(4)]
    dp = tmp_path / 'linear_prior_drive.npz'
    np.savez(dp, s=3e-7, R=R, **fit_prior([os.path.join(fake_sensor_root, f) for f in fl], R, n_files=4, seed=3))
    (tmp_path / 'config_drive.json').write_text(json.dumps(mk(dp)))
    L = dict(train=drive, val=['v'], calibration=['c'], test=['t'])
    (tmp_path / 'lists_drive.json').write_text(json.dumps(dict(name='drive', **L)))
    (tmp_path / 'lists_flower_drive.json').write_text(json.dumps(dict(name='flower_drive', train=fl + drive, val=['fv', 'v'], calibration=['fc', 'c'], test=['ft', 't'])))
    args = ['--odsi_root', str(root), '--patch_root', str(tmp_path / 'patches'), '--data_root', fake_sensor_root, '--prior', str(prior), '--config', str(cfg),
            '--lists_dir', str(tmp_path), '--prior_dir', str(tmp_path), '--counts', '{"train": 12, "val": 6, "calibration": 3, "test": 6}',
            '--n_prior_files', '4', '--workers', '1']
    MO.main(args)
    return tmp_path, fake_sensor_root, args, fl


def test_the_built_domain(domain):
    tmp, root, args, fl = domain
    tests, groups = [], []
    for f in range(3):
        L, info = load_file_lists(str(tmp / f'lists_oral_f{f}.json'), root)
        assert {k: len(v) for k, v in L.items()} == dict(train=12, val=6, calibration=3, test=6) and info['name'] == f'oral_f{f}'
        g = {k: {source_image(x) for x in v} for k, v in L.items()}
        assert not g['test'] & (g['train'] | g['val'] | g['calibration']) and not g['train'] & (g['val'] | g['calibration'])
        assert not set(L['val']) & set(L['calibration'])
        tests += L['test']; groups += sorted(g['test'])
        J = json.load(open(tmp / f'lists_flower_drive_oral_f{f}.json')); O = json.load(open(tmp / f'lists_oral_f{f}.json'))
        FD = json.load(open(tmp / 'lists_flower_drive.json'))
        assert all(J[k] == FD[k] + O[k] for k in L)
        for tag in (f'oral_f{f}', f'flower_drive_oral_f{f}', f'mix_flower_drive_oral_f{f}'):
            check_prior_file(load_config(str(tmp / f'config_{tag}.json')), str(tmp / f'linear_prior_{tag}.npz'))
        m = load_prior(str(tmp / f'linear_prior_mix_flower_drive_oral_f{f}.npz'))
        MX.check_mixture(m)
        assert m['names'].tolist() == ['flower', 'drive', 'oral'] and np.allclose(np.exp(m['log_pi']), 1 / 3)
        assert np.array_equal(m['mu_2'], load_prior(str(tmp / f'linear_prior_oral_f{f}.npz'))['mu'])
        ds = HFDSensorSim(root, 'train', load_config(str(tmp / f'config_mix_flower_drive_oral_f{f}.json')), prior_path=str(tmp / f'linear_prior_mix_flower_drive_oral_f{f}.npz'))
        ds.img_list = L['test']
        it = ds[0]
        assert it['x'].shape == (64, 64, 64) and it['w_mix'].shape == (3,) and it['w_mix'].sum() == pytest.approx(1.0)
    assert len(groups) == len(set(groups)) == 7                              # every group is tested in exactly one fold
    T, _ = load_file_lists(str(tmp / 'lists_oral_test.json'), root)
    assert T['test'] == tests and T['train'] == []
    x = sio.loadmat(tests[0])['truth']
    assert x.shape == (64, 64, 31) and x.dtype == np.float32
    txt = ''.join(open(tmp / n).read() for n in os.listdir(tmp) if n.endswith('.json'))
    assert '2018' not in txt.replace(json.load(open(tmp / 'lists_oral_f0.json'))['created'], '') and '/80' not in txt      # no date or recorded value leaves the script
    with pytest.raises(FileExistsError):
        MO.main(args)


def test_the_flower_part_of_the_pooled_prior(domain):
    tmp, root, _, fl = domain
    from data_loader.sensor_model import load_sensor
    from scripts.fit_linear_prior import fit_prior
    ff = fit_prior([os.path.join(root, f) for f in fl], load_sensor('device1', root)['R'], n_files=4)
    m, d, o = (np.load(tmp / f'linear_prior_{t}.npz') for t in ('flower_drive_oral_f1', 'drive', 'oral_f1'))
    np.testing.assert_allclose(3 * m['mu'] - d['mu'] - o['mu'], ff['mu'], atol=1e-12)


# ----------------------------------------------------------------------------- the analysis
FILES = [[f'o/G{f}{g}/G{f}{g}_i-p{i:03d}.mat' for g in range(4) for i in range(6)] for f in range(3)]
FILES_OF = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}


def _world(b_over_d=1.0, dj=1.0, bj=1.0, dj_v=1.0, noise=0.01, run_sd=0.0, seed=0):
    """Records with D_O of RMSE 2, B+_O of 2 * b_over_d, the joint D of dj times D_O (dj_v times D_X on F and V), the joint B+ of bj."""
    rng = np.random.default_rng(seed)
    hard = {x: np.exp(rng.normal(0, 0.3)) for fs in FILES + list(FILES_OF.values()) for x in fs}
    shift = {}

    def load(name):
        p = name.split('_')
        bp = name.endswith('_Bp')
        if name.startswith('p4_O_'):
            ratio = b_over_d[int(p[5])] if isinstance(b_over_d, dict) else b_over_d
            files, v, run = FILES[int(p[2][1])], 2 * (ratio if bp else 1.0), name[:11]
        elif name.startswith('p4_Z_'):
            files, v, run = [x for f in FILES for x in f], 8.0, p[2] + p[3]
        elif name.startswith('p4_J_'):
            files, run = FILES[int(p[2][1])] if p[4] == 'O' else FILES_OF[p[4]], p[2]
            v = 2 * (b_over_d * bj if bp else dj if p[4] == 'O' else dj_v)
        else:                                    # D_X and B_M on F and V
            dom = 'V' if '_on_V_' in name else 'F'
            m = re.search(r'_s(4\d)_', name)
            files, v, run = FILES_OF[dom], 2.0, 'old' + (m[1] if m else '43' if 'p3s' in name else '42')
        k = shift.setdefault((run, bp), np.exp(rng.normal(0, run_sd)))
        r = (v * k * np.array([hard[x] for x in files]) * np.exp(rng.normal(0, noise, len(files)))).tolist()
        flag = 'uncond' if bp else 'regress'
        pc = dict(B=dict(mean_rmse_pct=r), Bp=dict(mean_rmse_pct=r)) if bp else dict(L=dict(rmse_pct=[2 * x for x in r]), D=dict(rmse_pct=r))
        return dict(name=name, files=files, setting=dict(sigma=0.1), per_cube=pc, means=dict(Bp=dict(crps=1.0, cov90=0.9)),
                    provenance=dict(checkpoints={flag: dict(path=f'/x/{run}{bp}/c.pth', epoch=1, sha256=f'{run}{bp}')}))
    return load


def test_part1_verdicts():
    r, R = CO.part1(_world(0.8), FILES)
    assert {r['O1'][k]['verdict'] for k in CO.KEYS} == {'diffusion'} and r['O1']['device1_30']['ratio'] == pytest.approx(0.8, rel=0.02)
    assert r['O1']['device1_20']['n_clusters'] == 12 and r['O1_outcome'] == 'flower-like' and r['O1'][CO.MEAN]['verdict'] == 'reported only'
    assert r['O1b_trend_20_minus_60']['verdict'] == 'no detectable trend' and r['predictions']['1'] is False and r['predictions']['2'] is True
    assert r['against_linear']['device1_20']['D']['ratio'] == pytest.approx(0.5, rel=0.02)
    assert r['zero_shot']['D_F_device1_60']['ratio'] == pytest.approx(4, rel=0.05) and len(r['zero_shot']['D_M_device1_60']['per_run']) == 6
    r, _ = CO.part1(_world(1.0), FILES)
    assert {r['O1'][k]['verdict'] for k in CO.KEYS} == {'equal within 5 %'} and r['O1_outcome'] == 'neither'
    assert CO.part1(_world(1.3), FILES)[0]['O1_outcome'] == 'HSI-Drive-like' and len(R.ck) == 2 * 9 + 6 + 2 + 6 + 6 + 2
    r, _ = CO.part1(_world({20: 0.8, 30: 0.9, 40: 1.0, 60: 1.1}), FILES)
    t = r['O1b_trend_20_minus_60']
    assert t['verdict'] == 'diffusion gains with noise' and t['ratio'] == pytest.approx(0.8 / 1.1, rel=0.02) and r['O1_outcome'] == 'crossing'
    assert r['predictions']['1'] is True


def test_outcome_names_match_the_earlier_datasets():
    assert CO.outcome('diffusion', 'diffusion') == CO.outcome('diffusion', 'undecided') == 'flower-like'       # flowers, six and four seeds
    assert CO.outcome('undecided', 'regression') == 'HSI-Drive-like' and CO.outcome('undecided', 'undecided') == 'neither'
    e = lambda lo, hi: CO.better(dict(lo=lo, hi=hi))
    assert [e(-0.03, -0.01), e(0.01, 0.03), e(-0.03, 0.03), e(-0.03, 0.06)] == ['diffusion', 'regression', 'equal within 5 %', 'undecided']


def test_run_variation_widens_the_interval():
    a, b = (CO.part1(_world(0.95, run_sd=sd, seed=3), FILES)[0]['O1'][CO.MEAN] for sd in (0.0, 0.1))
    assert b['se_run'] > 5 * a['se_run'] and b['half_width'] > a['half_width'] and a['hi'] < 0
    s2, df = CO.run_variance([[0.0, 0.2], [0.1, 0.1], [0.3, 0.1]])
    assert df == 3 and s2 == pytest.approx((0.02 + 0 + 0.02) / 3)
    e = CO.t_interval(0.1, 0.03, 13)
    assert e['df'] == pytest.approx(12) and e['hi'] == pytest.approx(0.1 + 2.1788 * 0.03, abs=1e-4)
    e = CO.t_interval(0.0, 0.03, 13, [(4e-4, 6), (1e-4, 2)])
    assert e['se'] == pytest.approx(np.sqrt(14e-4)) and e['df'] == pytest.approx(14e-4 ** 2 / (9e-4 ** 2 / 12 + 4e-4 ** 2 / 6 + 1e-4 ** 2 / 2))
    with pytest.raises(ValueError, match='same number'):
        CO.nested([np.zeros(3), np.zeros(4)], [FILES[0][:3], FILES[1][:4]])


def test_part2_verdicts():
    r, _ = CO.part2(_world(1.0, dj=1.3, bj=1.0, dj_v=1.0), FILES, FILES_OF)
    assert r['O2_answer'] == dict(D='no', Bp='yes') and r['O5_answer'] == dict(F='yes', V='yes') and r['predictions']['7'] is True
    o = r['O3'][CO.MEAN]
    assert o['verdict'] == 'diffusion gains' and o['ratio'] == pytest.approx(1 / 1.3, rel=0.02) and r['O3']['device1_20']['verdict'] == 'reported only'
    assert r['O4']['O_device1_20']['verdict'] == 'diffusion' and r['O4']['F_device1_20']['verdict'] == 'equal within 5 %'
    assert r['O2']['D_device2_30']['verdict'] == r['O5']['F_device2_30']['verdict'] == 'reported only'
    assert r['reported_only']['Bp_J_over_Bp_M_V_device1_30']['ratio'] == pytest.approx(1, rel=0.02)
    r, _ = CO.part2(_world(1.0, dj_v=1.2), FILES, FILES_OF)
    assert r['O5_answer'] == dict(F='no', V='no') and r['O4']['V_device1_20']['verdict'] == 'diffusion'


def test_joint_run_variance_comes_from_the_flower_and_drive_cubes():
    r, _ = CO.part2(_world(1.0, run_sd=0.1, seed=5), FILES, FILES_OF)
    sh = r['sd_joint_runs'][f'Bp_over_D_{CO.MEAN}']
    assert 0.02 < sh < 0.4
    o = r['O4'][f'O_{CO.MEAN}']
    assert o['se_run'] == pytest.approx(sh / np.sqrt(3)) and r['sensitivity'][f'O4_O_{CO.MEAN}']['se_run'] != pytest.approx(o['se_run'])
    assert len(o['per_fold']) == 3 and o['fold_check'][0] < o['ratio'] < o['fold_check'][1]


def test_overfitting_of_the_prior_is_flagged(tmp_path):
    for f in CO.FOLDS:
        for s in CO.SEEDS:
            d = tmp_path / CO.oral_run('B', f, s); d.mkdir()
            last = 0.034 if (f, s) == (1, 43) else 0.0301
            d.joinpath('train_log.jsonl').write_text('\n'.join(json.dumps(x) for x in (
                dict(epoch=49, val_loss=None), dict(epoch=50, val_loss=0.030), dict(epoch=100, val_loss=last))) + '\n')
    r = CO.overfit_check(str(tmp_path))
    assert [k for k, v in r.items() if v['flagged']] == [CO.oral_run('B', 1, 43)] and r[CO.oral_run('B', 1, 43)]['best_epoch'] == 50


def test_records_that_do_not_fit_are_refused():
    w = _world()
    bad = lambda name: dict(w(name), setting=dict(sigma=0.2)) if name == CO.spec_name(1, 43, *SETTINGS[0]) else w(name)
    with pytest.raises(ValueError, match='another noise level'):
        CO.part1(bad, FILES)

    def two(name):
        r = w(name)
        if name == CO.spec_name(0, 42, *SETTINGS[1]):
            r['provenance']['checkpoints']['regress']['sha256'] = 'other'
        return r
    with pytest.raises(ValueError, match='two checkpoints'):
        CO.part1(two, FILES)

    def twin(name):                              # seed 43 read from seed 42's checkpoint: the seed variance would be 0
        r = w(name)
        if name.startswith('p4_O_f0_s43') and name.endswith('main'):
            r['provenance'] = w(name.replace('s43', 's42'))['provenance']
        return r
    with pytest.raises(ValueError, match='same checkpoint'):
        CO.part1(twin, FILES)


def test_reports_are_written_once(tmp_path):
    out = tmp_path / 'r.json'; out.write_text('{}')
    with pytest.raises(FileExistsError):
        CO.main(['--part', '1', '--out', str(out)])


# ----------------------------------------------------------------------------- the queue
def test_queue_covers_every_record_the_reports_read():
    J = QO.jobs()
    names = [j['name'] for j in J]
    assert len(names) == len(set(names)) and sum(n.startswith('train_') for n in names) == 24
    made = {j['out'] for j in J}
    rec = lambda n: os.path.join(QO.Q.EVAL, n + '.json')
    want = [rec(CO.spec_name(f, s, *st, k)) for f in CO.FOLDS for s in CO.SEEDS for st in SETTINGS for k in ('main', 'Bp')]
    want += [rec(CO.joint_name(f, d, *st, k)) for f in CO.FOLDS for d in 'OFV' for st in SETTINGS for k in ('main', 'Bp')]
    want += [rec(CO.zero_name(n, s, *st)) for n, ss in CO.ZERO_D.items() for s in ss for st in SETTINGS]
    want += [rec(CO.zero_name(n, 42, *st, 'Bp')) for n in CO.ZERO_B for st in SETTINGS]
    assert set(want) <= made
    order = {n: i for i, n in enumerate(names)}
    assert max(order[n] for n in names if n.startswith('p4_O_')) < min(order[n] for n in names if n.startswith('train_') and 'threesets' in n)
    by = {j['name']: j for j in J}
    for n, j in by.items():
        if n.startswith('train_'):
            c = j['cmd'](0)
            r = n[6:]
            assert c[c.index('--save_dir') + 1].endswith(r) and f"s{c[c.index('--seed') + 1]}_" in r
            lists, cfg = c[c.index('--file_lists') + 1], c[c.index('--sensor_config') + 1]
            fold = r.split('_f')[-1][0]
            assert lists.endswith(f'_f{fold}.json') and cfg.endswith(f'_f{fold}.json')
            assert ('mix_' in cfg) == ('threesets' in r and r.startswith('regress'))
    assert {j['name'] for j in QO.jobs((1,))} < set(names) and not any('threesets' in j['name'] for j in QO.jobs((1,)))
    k = by[CO.spec_name(2, 43, 'device1', 30, 'Bp')]
    assert any('b_kernel_uncond_x0_oral_f2_s43' in n for n in k['needs'])


def _stub(name, out, code='open(sys.argv[1], "w").close()', needs=(), **kw):
    return dict(name=name, needs=[str(n) for n in needs], out=str(out), cmd=lambda g: ['-c', 'import sys, os; ' + code, str(out)], **kw)


def test_a_failed_training_is_retried_once_and_only_its_dependents_are_dropped(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(QO.Q, 'free', lambda *a: True)
    a, b = tmp_path / 'runs' / 'a', tmp_path / 'runs' / 'b'
    monkeypatch.setattr(QO.Q, 'RUNS', str(tmp_path / 'runs'))
    count = "open(sys.argv[1] + '.tries', 'a').write('x'); "
    flaky = count + "len(open(sys.argv[1] + '.tries').read()) > 1 and open(sys.argv[1], 'w').close(); os.path.exists(sys.argv[1]) or sys.exit(1)"
    J = [_stub('train_a', a / 'DONE', count + 'sys.exit(1)', train=True), _stub('train_b', b / 'DONE', flaky, train=True),
         _stub('eval_a', tmp_path / 'ea', needs=[a / 'DONE']), _stub('report_a', tmp_path / 'ra', needs=[tmp_path / 'ea', tmp_path / 'eb'], gpu=False),
         _stub('eval_b', tmp_path / 'eb', needs=[b / 'DONE'])]
    assert QO.Q.run_queue(J, [0, 1], str(tmp_path / 'log'), poll=0.05) == ['train_a']
    assert (a / 'DONE.tries').read_text() == 'xx' == (b / 'DONE.tries').read_text() and (tmp_path / 'eb').exists() and not (tmp_path / 'ea').exists()
    assert "not run: ['eval_a', 'report_a']" in capsys.readouterr().out


def test_a_restarted_queue_leaves_a_living_training_alone(tmp_path, monkeypatch):
    import subprocess
    import sys
    monkeypatch.setattr(QO.Q, 'free', lambda *a: True)
    run = tmp_path / 'runs' / 'myrun'; run.mkdir(parents=True)
    p = subprocess.Popen([sys.executable, '-c', 'import sys, time; time.sleep(1.5); open(sys.argv[1], "w").write("first")', str(run / 'DONE')])
    (run / 'pid').write_text(str(p.pid))
    J = [_stub('train_myrun', run / 'DONE', 'open(sys.argv[1], "w").write("second")', train=True), _stub('eval', tmp_path / 'e', needs=[run / 'DONE'])]
    assert QO.Q.run_queue(J, [0], str(tmp_path / 'log'), poll=0.05) == []
    p.wait()
    assert (run / 'DONE').read_text() == 'first' and (tmp_path / 'e').exists() and not QO.Q.alive(str(run / 'pid'), 'myrun')
