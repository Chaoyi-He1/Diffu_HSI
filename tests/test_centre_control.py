"""Phase 3d addendum (spec 2026-12-17 two-dataset, section 8): the split of the joint regressor's loss into the pooled centre's
part and the mixing's part, its bootstrap interval, the pre-registered verdict and the evaluation queue."""
import json

import numpy as np
import pytest

from scripts.sensor import compare_centre_control as CC
from scripts.sensor import compare_two_domains as C2
from scripts.sensor import queue_centre_control as QC

FILES = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}


def _world(centre, mixing, noise=0.01, l_shift=0.0):
    """Records in which the control's RMSE is `centre` times the specialist's and the joint model's `mixing` times the control's."""
    rng = np.random.default_rng(0)
    hard = {d: np.exp(rng.normal(0, 0.3, 48)) for d in 'FV'}
    spec_names = {v[0] for v in C2.SPEC_F.values()}

    def load(name):
        if name in spec_names:
            dom, f, kind = 'F', 1.0, 'spec'
        else:
            m, dom = name.split('_')[1], name.split('_')[3]
            kind = 'ctl' if m.startswith('P') else 'mix' if m == 'M' else 'spec'
            f = dict(spec=1.0, ctl=centre, mix=centre * mixing)[kind]
        d = (2 * f * hard[dom] * np.exp(rng.normal(0, noise, 48))).tolist()
        lin = (3 * hard[dom] * (1.0 if kind == 'spec' else 1.3) + (l_shift if kind == 'ctl' else 0.0)).tolist()
        return dict(name=name, files=FILES[dom], setting=dict(sigma=0.1), per_cube=dict(L=dict(rmse_pct=lin), D=dict(rmse_pct=d)),
                    provenance=dict(checkpoints=dict(regress=dict(path='p', epoch=7, sha256='s'))))
    return load


def test_the_loss_splits_into_centre_and_mixing():
    r = CC.compare(_world(1.2, 1.1))
    assert len(r['cells']) == 10 and set(r['domains']) == {'F', 'V'}
    for p in r['cells'].values():
        assert p['T']['log'] == pytest.approx(p['C']['log'] + p['X']['log'], abs=1e-12)
        assert p['C']['ratio'] == pytest.approx(1.2, rel=0.02) and p['X']['ratio'] == pytest.approx(1.1, rel=0.02)
    d = r['domains']['V']
    assert d['share']['share'] == pytest.approx(np.log(1.2) / np.log(1.32), abs=0.03) and d['share']['n_clusters'] == 12
    assert r['means']['F_device1_30']['L_pooled'] == pytest.approx(1.3 * r['means']['F_device1_30']['L_specialist'])
    assert r['checkpoints']['F']['epoch'] == 7


def test_verdicts_follow_the_spec():
    assert {d['verdict'] for d in CC.compare(_world(1.3, 1.0))['domains'].values()} == {'centre'}
    r = CC.compare(_world(1.0, 1.3))
    assert {d['verdict'] for d in r['domains'].values()} == {'mixing'}
    assert all(d['prediction_1']['share_below_half'] and d['prediction_1']['ratio_within_bound'] for d in r['domains'].values())
    assert not CC.compare(_world(1.3, 1.0))['domains']['F']['prediction_1']['ratio_within_bound']
    assert CC.verdict(dict(lo=0.4, hi=0.6)) == 'both' and CC.verdict(dict(lo=0.51, hi=0.9)) == 'centre' and CC.verdict(dict(lo=0.1, hi=0.49)) == 'mixing'


def test_share_interval_is_a_cluster_bootstrap():
    files = FILES['F']
    t = np.linspace(0.1, 0.4, 48)
    s = CC.share_interval(0.25 * t, t, files, n_boot=500)
    assert s['share'] == pytest.approx(0.25) and s['lo'] == pytest.approx(0.25) and s['hi'] == pytest.approx(0.25)     # the same share in every cube
    c = np.where(np.arange(48) < 24, 0.0, 0.2)                    # the first six clusters carry no centre part, the last six all of it
    s = CC.share_interval(c, np.full(48, 0.2), files, n_boot=4000)
    assert s == CC.share_interval(c, np.full(48, 0.2), files, n_boot=4000)                                             # seeded
    sd = np.sqrt(0.25 / 12)                                       # share of a draw = fraction of the 12 drawn clusters from the second half
    assert s['share'] == pytest.approx(0.5) and s['lo'] == pytest.approx(0.5 - 1.96 * sd, abs=0.09) and s['hi'] == pytest.approx(0.5 + 1.96 * sd, abs=0.09)
    with pytest.raises(ValueError, match='not positive'):
        CC.share_interval(c, np.full(48, -0.1), files)


def test_records_that_do_not_belong_together_are_refused():
    with pytest.raises(ValueError, match='L of the control'):
        CC.compare(_world(1.2, 1.1, l_shift=0.01))
    load = _world(1.2, 1.1)

    def other_cubes(name):
        r = load(name)
        return dict(r, files=r['files'][::-1]) if name.startswith('p3d_PV') else r
    with pytest.raises(ValueError, match='not of the same cubes'):
        CC.compare(other_cubes)


def test_report_is_written_once(tmp_path, monkeypatch):
    load = _world(1.2, 1.1)
    names = [C2.record_names(m, d, dev, snr)[0] for d in 'FV' for m in (d, 'M') for dev, snr in C2.SETTINGS] + \
            [CC.control_name(d, dev, snr) for d in 'FV' for dev, snr in C2.SETTINGS]
    for n in names:
        (tmp_path / f'{n}.json').write_text(json.dumps(load(n)))
    out = tmp_path / 'report.json'
    CC.main(['--eval_dir', str(tmp_path), '--out', str(out)])
    assert json.loads(out.read_text())['domains']['F']['verdict'] in ('centre', 'mixing', 'both')
    with pytest.raises(FileExistsError):
        CC.main(['--eval_dir', str(tmp_path), '--out', str(out)])


def test_queue_evaluates_both_controls_on_the_pooled_prior(monkeypatch):
    monkeypatch.setattr(QC.Q, 'best', lambda name: 77)
    J = QC.jobs()
    assert len(J) == 11 and J[-1]['gpu'] is False and len(J[-1]['needs']) == 10
    by = {j['name']: j for j in J}
    f, v = by['p3d_PF_on_F_device1_30_main']['cmd'](0), by['p3d_PV_on_V_device2_30_main']['cmd'](0)
    assert f[f.index('--subset') + 1] == 'ddpm' and '--file_lists' not in f and f[f.index('--snr_db') + 1] == '30'
    assert v[v.index('--file_lists') + 1].endswith('lists_drive.json') and v[v.index('--sensor_device') + 1] == 'device2'
    for cmd, run in ((f, 'regress_fam_l1_flower_pooledprior_b64'), (v, 'regress_fam_l1_drive_pooledprior_b64')):
        assert cmd[cmd.index('--sensor_config') + 1].endswith('config_flower_drive.json') and cmd[cmd.index('--prior') + 1].endswith('linear_prior_flower_drive.npz')
        assert cmd[cmd.index('--regress') + 1].endswith(f'{run}/checkpoint_epoch_77.pth') and cmd[cmd.index('--methods') + 1:][:2] == ['L', 'D']
    assert by['p3d_PF_on_F_device1_30_main']['needs'][0].endswith('regress_fam_l1_flower_pooledprior_b64/DONE')
