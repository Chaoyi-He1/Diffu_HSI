"""Phase 6, joint training: the joint data set gives the items of the single runs, the joint trainer their losses and gradients, a joint run resumes exactly and refuses another
one, runs without the new options are what they were, and the queue asks for Phase 5's trainings with the named differences only. Synthetic data; one test reads real monitoring
and training patches of flowers and HSI-Drive."""
import json
import os
import shutil
import subprocess
import types
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io as sio
import torch

import main_2d_residual_fsdp as TR
from data_loader import joint_sensor_sim as J
from data_loader.hfd_sensor_sim import HFDSensorSim, sensor_collate_fn
from data_loader.sensor_config import default_training_fields, load_config, load_file_lists
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from model.diffusion_trainer import DiffusionTrainer
from model.joint_wiener import JointSpectralTrainer, joint_trainer
from model.residual_wrapper import batch_to_cond, build_residual_model
from scripts.sensor import check_run_args as CA
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import p6_domains as D6
from scripts.sensor import p6_queue as PQ
from scripts.sensor import queue_phase3cd as Q
from scripts.sensor import spatial_records as N

CPU = torch.device('cpu')
BASE = '9ddf1ff'                                 # the last commit without --joint
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS, TURNS = ('F', 'V', 'O0'), dict(F='square', V='mirror', O0='mirror')
REGRESS = dict(augment_cubes=True, sequential_only=True)


def cubes(folder, names, seed, rank):
    rng = np.random.default_rng(seed); basis = rng.standard_normal((31, rank)); os.makedirs(folder, exist_ok=True)
    for n in names:
        x = rng.standard_normal((16, 16, rank)).cumsum(0).cumsum(1) @ basis.T; sio.savemat(os.path.join(folder, n), {'truth': ((x - x.min()) / (x.max() - x.min())).astype(np.float32)})


@pytest.fixture(scope='module')
def world(fake_sensor_root, synthetic_prior, tmp_path_factory):
    """Flowers from the loader's split, 'HSI-Drive' and 'oral' from lists; one spatial prior and config each, the oral one without snapshot tables and with another floor; a
    pooled world; the joint jsons S and P."""
    tmp = tmp_path_factory.mktemp('p6'); root = str(tmp / 'root'); shutil.copytree(fake_sensor_root, root); lists = {}
    for d, rank, seed in (('V', 4, 5), ('O0', 6, 6)):
        cubes(os.path.join(root, d), [f'{d}_{i}.mat' for i in range(18)], seed, rank); f = [f'{d}/{d}_{i}.mat' for i in range(18)]; lists[d] = str(tmp / f'lists_{d}.json')
        json.dump(dict(name=d, train=f[:10], val=f[10:14], calibration=f[14:16], test=f[16:]), open(lists[d], 'w'))
    np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7); files = {}
    json.dump(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz'), open(tmp / 'c.json', 'w'))
    for d in ('F', 'V', 'O0', 'P0'):
        prior, cfg = str(tmp / f'prior_{d}.npz'), str(tmp / f'config_{d}.json'); files[d] = cfg, prior
        MS.main(['--domain', 'flower', '--data_root', root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'), '--out', prior, '--config_out', cfg,
                 *(['--file_lists', lists[d]] if d in lists else []), *([] if d in 'FV' else ['--no_snapshot'])])
        if d == 'O0':
            c = json.load(open(cfg)); json.dump(dict(c, s_floor01=0.004), open(cfg, 'w'))
        WD.load_field(prior, CPU, first=True)
    json.dump(dict(flower=dict(test=['MatFlower60/Test/P030/1_1.mat']), drive=dict(test=['V/V_17.mat'])), open(tmp / 'fresh.json', 'w'))
    w = SimpleNamespace(root=root, tmp=tmp, files=files, lists=lists, fresh=(str(tmp / 'fresh.json'),), cfg={d: load_config(files[d][0]) for d in files}); w.S, w.P = (write_joint(w, v) for v in 'SP')
    return w


@pytest.fixture(autouse=True)
def no_real_lists(world, monkeypatch, request):
    """The synthetic flowers hold no gate cube, and the second list of fresh test cubes may not be drawn yet."""
    if 'dataset' not in request.keywords:
        monkeypatch.setattr(TR, 'exclude_gate', lambda val, root: None); monkeypatch.setattr(J, 'FRESH_TESTS', world.fresh)


def write_joint(w, version, name=None, **change):
    parts = []
    for s in SETS:
        cfg, prior = w.files[s if version == 'S' else 'P0']; f = w.lists.get(s)
        parts.append(dict(set=s, world=s if version == 'S' else 'P0', config=cfg, prior=prior, file_lists=f, symmetry=TURNS[s], n_train=10 if f else len(single(w, 'F', 'train')),
                          sha256=dict(config=file_sha256(cfg), prior=file_sha256(prior), basis=file_sha256(WD.basis_file(prior)), file_lists=f and file_sha256(f))))
    path = str(w.tmp / f'{name or "joint_" + version}.json'); json.dump(dict(dict(name=f'joint{version}_f0', version=version, fold=0, parts=parts, git_head=None, created='now'), **change), open(path, 'w'))
    return path


def single(w, s, split, world=None, **kw):
    """The data set of a run on one dataset alone, built without the code under test."""
    d = world or s; cfg, prior = w.files[d]; ds = HFDSensorSim(w.root, split, w.cfg[d], prior_path=prior, **kw)
    if s in w.lists:
        ds.img_list = load_file_lists(w.lists[s], w.root)[0]['train' if split == 'train' else 'val']
    return ds


def arguments(w, kind, version='S', *more, save='run', epochs=2, joint=None):
    loss = ['--mode', 'uncond_w3', '--prediction_type', 'x0', '--loss_type', 'l2'] if kind == 'B' else ['--mode', 'regress_fam', '--prediction_type', 'direct', '--loss_type', 'l1', '--augment_cubes', '--sequential_only']
    return TR.get_parser().parse_args([*loss, '--ds', '1', '--base_channels', '16', '--batch_size', '4', '--num_workers', '0', '--num_epochs', str(epochs), '--save_every', '1', '--val_every', '1',
                                       '--keep_last', '100', '--device', 'cpu', '--data_root', w.root, '--joint', joint or getattr(w, version), '--save_dir', str(w.tmp / save), *more])


def same(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- the data set
@pytest.mark.parametrize('kind', 'BD')
@pytest.mark.parametrize('version', 'SP')
def test_every_item_is_the_single_runs_item(world, kind, version):
    train, val = TR.make_datasets(arguments(world, kind, version)); noise = {}; assert len(train) == sum(len(single(world, s, 'train')) for s in SETS) and len(val) == len(single(world, 'F', 'test')) + 8
    for e in (0, 1):
        train.set_epoch(e); i = 0
        for j, s in enumerate(SETS):
            d = s if version == 'S' else 'P0'; opt = dict(REGRESS, symmetry=TURNS[s]) if kind == 'D' else {} if d in 'FV' else dict(sequential_only=True)      # B: no snapshot reading without tables
            ds = single(world, s, 'train', d, **opt); ds.set_epoch(e)
            for k in range(len(ds)):
                a = train[i]; assert a.pop('dom') == j and same(a, ds[k]) and train.img_list[i] == ds.img_list[k]; noise[e, i] = a['y']; i += 1
            if kind == 'B' and d not in 'FV':                    # the cube, all that a diffusion prior sees, is the one of any other reading
                plain = single(world, s, 'train', d); plain.set_epoch(e); assert np.array_equal(plain._cube(0), ds._cube(0)) and [plain.draw_setting(k)[1] for k in range(10)] == [ds.draw_setting(k)[1] for k in range(10)]
        with pytest.raises(IndexError):
            train[i]
    assert all(not np.array_equal(noise[0, i], noise[1, i]) for i in range(len(train)))
    i = 0
    for s in SETS:                                               # the monitoring set stays in epoch 0, unturned
        d = s if version == 'S' else 'P0'; ds = single(world, s, 'test', d, **({} if kind == 'B' and d in 'FV' else dict(sequential_only=True)))
        for k in range(len(ds)):
            a = val[i]; a.pop('dom'); assert same(a, ds[k]); i += 1


def test_the_loader_carries_the_part_and_its_workers_see_the_epoch(world):
    a = arguments(world, 'D', 'S', '--num_workers', '2'); a.num_workers = 2; train, _ = TR.make_datasets(a); got = {}
    for e in (0, 1):
        loader = TR.make_loader(train, a, 4, True, 0, 1, CPU); loader.sampler.set_epoch(0); train.set_epoch(e); order = list(loader.sampler); got[e] = next(iter(loader))
        want = [train[i] for i in order[:4]]; assert got[e]['dom'].tolist() == [q['dom'] for q in want] and got[e]['dom'].dtype == torch.long
        plain = sensor_collate_fn(want); assert set(got[e]) == set(plain) | {'dom'} and all(torch.equal(got[e][k], v) for k, v in plain.items())
    assert not torch.equal(got[0]['y'], got[1]['y'])


def test_what_a_checkpoint_of_a_joint_run_records(world):
    a = arguments(world, 'D'); train, _ = TR.make_datasets(a); e = train.checkpoint_extra(); own = single(world, 'V', 'train', **REGRESS, symmetry='mirror').checkpoint_extra()
    assert e['sensor_config_sha'] == train.config_sha == file_sha256(world.S) == e['joint']['sha256'] and [e['joint'][k] for k in ('name', 'version', 'fold')] == ['jointS_f0', 'S', 0]
    assert e['augment_cubes'] is e['sequential_only'] is True and e['sensor_device'] == 'device1' and 's_floor01' not in e and 'symmetry' not in e
    assert [(p['set'], p['world'], p['symmetry'], p['extra']['s_floor01']) for p in e['joint']['parts']] == [('F', 'F', 'square', 0.01), ('V', 'V', 'mirror', 0.01), ('O0', 'O0', 'mirror', 0.004)]
    assert e['joint']['parts'][1]['extra'] == dict(own, file_lists=e['joint']['parts'][1]['extra']['file_lists']) and e['joint']['parts'][1]['sha256']['prior'] == file_sha256(world.files['V'][1])


def test_wrong_files_are_refused(world, tmp_path):
    w = world; make = lambda path: TR.make_datasets(arguments(w, 'D', joint=path))
    for i, what in enumerate(('config', 'prior', 'basis', 'file_lists')):
        d = json.load(open(w.S)); d['parts'][1]['sha256'][what] = 'x'; json.dump(d, open(tmp_path / f'{i}.json', 'w'))
        with pytest.raises(ValueError, match=what):
            make(str(tmp_path / f'{i}.json'))
    d = json.load(open(w.S)); d['parts'][2]['n_train'] = 11; json.dump(d, open(tmp_path / 'n.json', 'w'))
    with pytest.raises(ValueError, match='10 training files of O0, not 11'):
        make(str(tmp_path / 'n.json'))
    d = json.load(open(w.S)); c = str(tmp_path / 'c.json'); json.dump(dict(w.cfg['V'], P_y=49.0), open(c, 'w')); d['parts'][1].update(config=c); d['parts'][1]['sha256']['config'] = file_sha256(c); json.dump(d, open(tmp_path / 'r.json', 'w'))
    with pytest.raises(ValueError, match='another sensor or noise rule'):
        make(str(tmp_path / 'r.json'))
    d['parts'][1]['config'] = w.files['F'][0]; d['parts'][1]['sha256']['config'] = file_sha256(w.files['F'][0]); json.dump(d, open(tmp_path / 'p.json', 'w'))
    with pytest.raises(ValueError, match='belongs to another prior'):
        make(str(tmp_path / 'p.json'))


def test_no_held_out_cube_is_trained_on_or_monitored(world, tmp_path, monkeypatch):
    assert not J.held_out(J.load_joint(world.S), world.root) & set(TR.make_datasets(arguments(world, 'D'))[0].img_list)
    for bad in ('V/V_3.mat', 'O0/O0_11.mat', 'MatFlower60/Train/P022/a_1.mat', 'MatFlower60/Train/P023/d_1.mat'):      # of the training or the monitoring part of each
        f = tmp_path / 'fresh.json'; f.write_text(json.dumps(dict(flower=dict(test=[bad]), drive=dict(test=[])))); monkeypatch.setattr(J, 'FRESH_TESTS', (str(f),))
        with pytest.raises(ValueError, match='1 files are also test'):
            TR.make_datasets(arguments(world, 'D'))
    monkeypatch.setattr(J, 'FRESH_TESTS', (str(tmp_path / 'not_drawn.json'),))
    with pytest.raises(FileNotFoundError):
        TR.make_datasets(arguments(world, 'D'))


# ----------------------------------------------------------------------------- the trainer
@pytest.fixture(scope='module')
def trainers(world):
    ab = DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars
    return [WD.SpectralWienerTrainer(WD.load_field(world.files[s][1], CPU), CPU, ab, symmetry=TURNS[s]) for s in SETS]


def draws(tr, n, seed):
    f = tr.field; return (f.mu + f.idct(f.spectral(torch.randn((n, f.C, f.H * f.W), generator=torch.Generator().manual_seed(seed), dtype=torch.float64), torch.sqrt(f.w)[None].expand(n, -1, -1)))).float()


def net(seed=0):
    torch.manual_seed(seed); m = build_residual_model('uncond_w3', 16)
    for p in m.parameters():                                     # its output layer starts at zero
        p.data.add_(0.02 * torch.randn_like(p))
    return m


@pytest.mark.parametrize('train', [True, False])
def test_a_batch_of_one_dataset_gets_exactly_its_own_trainers_loss_and_gradient(world, trainers, train):
    joint, m = joint_trainer(J.load_joint(world.S)['parts'], CPU, trainers[0].alpha_bars), net().train(train); assert len({tr.K for tr in trainers}) > 1
    for j, tr in enumerate(trainers):
        x, out = draws(tr, 5, j), []
        for t, cond in ((tr, None), (joint, dict(sensor=None, dom=torch.full((5,), j)))):
            m.zero_grad(); torch.manual_seed(7 + j); loss, info = t.get_loss(m, x, cond); loss.backward(); out.append([loss.detach(), info['per_sample'], info['t'], *(p.grad.clone() for p in m.parameters() if p.grad is not None)])
        assert len(out[0]) == len(out[1]) > 50 and all(torch.equal(a, b) for a, b in zip(*out)) and float(out[0][-1].abs().max()) > 0


def test_a_mixed_batch_gives_every_cube_the_loss_of_its_own_trainer(trainers, monkeypatch):
    """The same turns, levels and noise: the loss of every cube, and the gradient as the weighted sum of the single trainers' (a U-Net's rounding depends on the size of its batch, so the
    exact comparison is with one linear layer in float64)."""
    joint, dom = JointSpectralTrainer(trainers), torch.tensor([2, 0, 1, 1, 2, 0, 0]); x0 = torch.stack([draws(trainers[j], 1, 20 + i)[0] for i, j in enumerate(dom)])
    torch.manual_seed(1); lin = torch.nn.Conv2d(192, 64, 1).double(); linear = lambda a, c, t: lin(torch.cat([a, c['x0_hat'], c['s_post']], 1).double()); linear.training = True
    for m, params, tol, gtol in ((net().train(), None, 2e-5, None), (linear, lin, 3e-7, 1e-6)):
        torch.manual_seed(3); loss, info = joint.get_loss(m, x0, dict(dom=dom)); torch.manual_seed(3)
        k = torch.randint(0, 2, (7, 3)); k = torch.stack([trainers[j].allowed(k[i]) for i, j in enumerate(dom)]); t = trainers[0].draw_t(7); assert torch.equal(t, info['t']) and torch.equal(info['per_sample'].mean(), loss)
        x = WD.turn(x0, k); eps, parts = torch.randn_like(x), 0.0   # of the turned cubes: randn_like fills a tensor in the order of its strides
        for j, tr in enumerate(trainers):
            i = (dom == j).nonzero()[:, 0]
            with monkeypatch.context() as mp:
                mp.setattr(torch, 'randn_like', lambda a: eps[i]); own, one = tr.get_loss(lambda *a: m(*a), x[i], t=t[i])      # no .training: the cubes are turned already
            parts = parts + own * len(i) / 7; torch.testing.assert_close(info['per_sample'][i], one['per_sample'], rtol=tol, atol=0)
        if params is not None:
            for a, b in zip(torch.autograd.grad(loss, params.parameters()), torch.autograd.grad(parts, params.parameters())):
                torch.testing.assert_close(a, b, rtol=0, atol=gtol * float(b.abs().max()))
    for bad in (dict(dom=torch.full((7,), 3)), dict(dom=dom[:5])):
        with pytest.raises(ValueError, match='does not name one of 3 parts'):
            joint.get_loss(linear, x0, bad)


def test_the_turns_are_those_of_each_cubes_dataset(trainers, monkeypatch):
    import model.joint_wiener as JW
    seen = []; monkeypatch.setattr(JW, 'turn', lambda x, k: seen.append(k) or x); m = lambda a, c, t: torch.zeros_like(a); m.training = True; dom = torch.arange(3).repeat(40)
    JointSpectralTrainer(trainers).get_loss(m, torch.zeros(120, 64, 16, 16), dict(dom=dom)); k = seen[0]
    assert bool(k[dom == 0].any(0).all()) and all(k[dom == j].any(0).tolist() == [False, True, False] for j in (1, 2)) and k.dtype == torch.bool


def test_an_untrained_network_has_loss_one_on_every_dataset(world, trainers):
    dom = torch.arange(3).repeat(100); x = torch.zeros(300, 64, 16, 16); torch.manual_seed(0)
    for j, tr in enumerate(trainers):
        x[dom == j] = draws(tr, 100, j)
    per = JointSpectralTrainer(trainers).get_loss(WD.zero_net, x, dict(dom=dom))[1]['per_sample']; assert all(abs(float(per[dom == j].mean()) - 1) < 0.1 for j in range(3))
    P = joint_trainer(J.load_joint(world.P)['parts'], CPU, trainers[0].alpha_bars); assert len({id(t.field) for t in P.trainers}) == 1 and [t.symmetry for t in P.trainers] == list(TURNS.values())
    with pytest.raises(ValueError, match='share the noise schedule'):
        JointSpectralTrainer([trainers[0], WD.SpectralWienerTrainer(trainers[1].field, CPU, trainers[0].alpha_bars, augment=False)])


# ----------------------------------------------------------------------------- a run
def weights(path):
    return torch.load(path, map_location='cpu', weights_only=False)


@pytest.mark.parametrize('kind', 'BD')
def test_a_joint_run_resumes_exactly_and_keeps_one_optimizer_state(world, kind, monkeypatch, tmp_path):
    more = ('--light_checkpoints', '--resume', 'auto', '--limit_files', '6'); full, cut = (arguments(world, kind, 'S', *more, save=f'{tmp_path}/{n}') for n in ('full', 'cut')); TR.main(full)
    one, calls = TR.train_one_epoch, []

    def stops(*a, **k):
        if len(calls) == 1 and not os.path.exists(os.path.join(cut.save_dir, 'again')):
            raise KeyboardInterrupt
        calls.append(1); return one(*a, **k)
    monkeypatch.setattr(TR, 'train_one_epoch', stops)
    with pytest.raises(KeyboardInterrupt):
        TR.main(cut)
    open(os.path.join(cut.save_dir, 'again'), 'w').close(); assert 'optimizer_state_dict' in weights(f'{cut.save_dir}/checkpoint_epoch_1.pth'); TR.main(cut)
    a, b = (weights(f'{r.save_dir}/checkpoint_epoch_2.pth') for r in (full, cut)); assert all(torch.equal(v, b['model_state_dict'][k]) for k, v in a['model_state_dict'].items())
    assert all(torch.equal(v['exp_avg'], b['optimizer_state_dict']['state'][k]['exp_avg']) for k, v in a['optimizer_state_dict']['state'].items()) and a['scheduler_state_dict'] == b['scheduler_state_dict']
    for r in (full, cut):
        assert sorted(f for f in os.listdir(r.save_dir) if f.endswith(('.pth', '.tmp'))) == ['checkpoint_epoch_1.pth', 'checkpoint_epoch_2.pth'] and open(f'{r.save_dir}/DONE').read() == '2\n'
        light = weights(f'{r.save_dir}/checkpoint_epoch_1.pth'); assert set(a) - set(light) == {'optimizer_state_dict'} and light['meta']['joint'] == a['meta']['joint'] and light['epoch'] == 0
        log = [json.loads(l) for l in open(f'{r.save_dir}/train_log.jsonl')]; assert [q['epoch'] for q in log] == [1, 2] and all(abs(q['val_loss'] - (len(single(world, 'F', 'test')) * q['val_loss_F'] + 4 * q['val_loss_V'] + 4 * q['val_loss_O0']) / q['val_n']) < 1e-5 for q in log)
    meta = a['meta']; assert meta['prior_sha256'] == meta['sensor_config_sha'] == file_sha256(world.S) and meta['args']['joint'] == meta['args']['prior'] == meta['args']['sensor_config'] == world.S and 'symmetry' not in meta
    with pytest.raises(ValueError, match='epoch 0 holds no optimizer state'):
        TR.build_everything(arguments(world, kind, 'S', '--resume', f'{full.save_dir}/checkpoint_epoch_1.pth'), TR.NO_DIST, CPU)


def test_light_checkpoints_are_rewritten_down_to_the_first_light_one(tmp_path):
    full = lambda e: dict(epoch=e - 1, model_state_dict=dict(w=torch.full((3,), float(e))), optimizer_state_dict=dict(m=torch.zeros(500)), scheduler_state_dict={}, meta=dict(a=e)); path = lambda e: tmp_path / f'checkpoint_epoch_{e}.pth'
    for e in (2, 9, 10, 11, 12):                                 # 10 and 11: the run was killed between saving 11 and lightening 10; 2 lies below a light one and is not looked at
        torch.save({k: v for k, v in full(e).items() if e != 9 or k != 'optimizer_state_dict'}, path(e))
    TR.lighten_checkpoints(str(tmp_path)); has = {e: 'optimizer_state_dict' in weights(path(e)) for e in (2, 9, 10, 11, 12)}; assert has == {2: True, 9: False, 10: False, 11: False, 12: True} and len(os.listdir(tmp_path)) == 5
    ck = weights(path(10)); assert ck['meta'] == dict(a=10) and torch.equal(ck['model_state_dict']['w'], torch.full((3,), 10.0)) and path(10).stat().st_size < path(12).stat().st_size
    one = tmp_path / 'one'; one.mkdir(); torch.save(full(1), one / 'checkpoint_epoch_1.pth'); TR.lighten_checkpoints(str(one)); assert 'optimizer_state_dict' in weights(one / 'checkpoint_epoch_1.pth')


def test_another_run_is_not_resumed(world, tmp_path):
    a = arguments(world, 'B', 'S', '--limit_files', '2', save=str(tmp_path / 'r'), epochs=1); TR.main(a); go = lambda kind='B', version='S', *m, joint=None: TR.build_everything(arguments(world, kind, version, '--resume', 'auto', *m, save=str(tmp_path / 'r'), epochs=1, joint=joint), TR.NO_DIST, CPU)
    assert go().start_epoch == 1; other = write_joint(world, 'S', name='other', created='later')
    for args, what in ((('B', 'P'), 'prior_sha256.*sensor_config_sha'), (('D', 'S'), 'mode'), (('B', 'S', '--seed', '43'), 'seed')):
        with pytest.raises(ValueError, match=what):
            go(*args)
    with pytest.raises(ValueError, match='prior_sha256'):
        go(joint=other)
    lone = TR.get_parser().parse_args(['--mode', 'uncond_w3', '--prediction_type', 'x0', '--loss_type', 'l2', '--ds', '1', '--base_channels', '16', '--device', 'cpu', '--data_root', world.root, '--sensor_config', world.files['F'][0],
                                       '--prior', world.files['F'][1], '--save_dir', str(tmp_path / 'r'), '--resume', 'auto'])
    with pytest.raises(ValueError, match='prior_sha256'):
        TR.build_everything(lone, TR.NO_DIST, CPU)
    shutil.copy(world.files['O0'][1], tmp_path / 'keep.npz')
    try:                                                         # the prior changed under the same joint json
        with np.load(world.files['O0'][1]) as z:
            np.savez(world.files['O0'][1], **dict(z, mu=z['mu'] + 0.01))
        with pytest.raises(ValueError, match='the prior of O0'):
            go()
    finally:
        shutil.copy(tmp_path / 'keep.npz', world.files['O0'][1])
    dist = SimpleNamespace(enabled=True, rank=0, world=2, local_rank=0)
    with pytest.raises(ValueError, match='one process'):
        TR.build_everything(a, dist, CPU)


def test_what_joint_does_not_go_with(world, capsys):
    base = ['--save_dir', 'x', '--ds', '1', '--mode', 'uncond_w3', '--prediction_type', 'x0', '--loss_type', 'l2']; parse = lambda *m: TR.get_parser().parse_args([*base, *m]); TR.check_mode_args(parse('--joint', world.S))
    for more in (('--sensor_config', 'c'), ('--prior', 'p')):
        with pytest.raises(SystemExit):
            parse(*more, '--joint', world.S)
        with pytest.raises(ValueError, match='--joint'):
            TR.check_mode_args(parse('--joint', world.S, *more))
    for more in (('--file_lists', 'f'), ('--symmetry', 'mirror'), ('--mode', 'uncond_w'), ('--mode', 'uncond')):
        with pytest.raises(ValueError, match='--joint'):
            TR.check_mode_args(parse('--joint', world.S, *more))
    with pytest.raises(ValueError, match='--joint'):
        TR.check_mode_args(arguments(world, 'D', 'S', '--random_sensor'))


def test_runs_without_the_new_options_are_what_they_were(world, tmp_path):
    r = subprocess.run(['git', '-C', REPO, 'show', f'{BASE}:main_2d_residual_fsdp.py'], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f'git cannot show {BASE}')
    old = types.ModuleType('before'); old.__file__ = TR.__file__; exec(compile(r.stdout, 'before', 'exec'), old.__dict__); old.exclude_gate = lambda val, root: None; done = []
    for d, kind in (('F', 'B'), ('V', 'D')):
        cmd = [*(['--mode', 'uncond_w3', '--prediction_type', 'x0', '--loss_type', 'l2'] if kind == 'B' else ['--mode', 'regress_fam', '--prediction_type', 'direct', '--loss_type', 'l1', '--augment_cubes', '--sequential_only', '--symmetry', 'mirror']),
               '--ds', '1', '--base_channels', '16', '--batch_size', '4', '--num_workers', '0', '--num_epochs', '1', '--val_every', '1', '--device', 'cpu', '--data_root', world.root, '--sensor_config', world.files[d][0], '--prior', world.files[d][1],
               *(['--file_lists', world.lists[d]] if d in world.lists else [])]; out = []
        for m, n in ((old, 'old'), (TR, 'new')):
            a = m.get_parser().parse_args([*cmd, '--save_dir', str(tmp_path / f'{n}_{d}')]); m.main(a); ck = weights(f'{a.save_dir}/checkpoint_epoch_1.pth'); log = json.loads(open(f'{a.save_dir}/train_log.jsonl').read())
            [q.pop('save_dir') for q in (ck['meta']['args'], vars(a))]; out.append((vars(a), ck['meta'], ck['model_state_dict'], {k: v for k, v in log.items() if k not in ('sec', 'data_sec', 'elapsed_hours')}, sorted(ck)))
        assert out[0][0] == out[1][0] and out[0][1] == out[1][1] and out[0][3] == out[1][3] and out[0][4] == out[1][4] and all(torch.equal(v, out[1][2][k]) for k, v in out[0][2].items()); done.append(out)
    assert not {'joint', 'light_checkpoints'} & set(done[0][0][0]) and set(done[0][0][3]) >= {'val_loss', 'val_n'} and not any(k.startswith('val_loss_') for k in done[0][1][3])
    b = dict(x=torch.zeros(1, 64, 2, 2), x0_hat=torch.zeros(1, 64, 2, 2), s_post=torch.ones(1, 64, 2, 2)); assert batch_to_cond('uncond_w3', b, 0.0, CPU)[1] == {'sensor': None} and set(batch_to_cond('regress_fam', b, 0.0, CPU)[1]) == {'sensor', 'x0_hat', 's_post'}


# ----------------------------------------------------------------------------- real files
@pytest.mark.dataset
def test_real_flower_and_drive_items_are_the_specialists(data_root, tmp_path, monkeypatch):
    if not all(os.path.exists(f) for d in 'FV' for f in (*N.spatial(d), WD.basis_file(N.spatial(d)[1]))):
        pytest.skip('no spatial priors on this machine')
    fresh = [f for f in J.FRESH_TESTS if os.path.exists(f)]; monkeypatch.setattr(J, 'FRESH_TESTS', fresh); assert fresh and D6.TEST2 in (*fresh, os.path.join(os.path.dirname(fresh[0]), 'lists_fresh_test2.json')); parts, own = [], {}
    for d in 'FV':
        cfg, prior = N.spatial(d); f = N.LISTS[d]; parts.append(dict(set=d, world=d, config=cfg, prior=prior, file_lists=f, symmetry=N.SYMMETRY[d], n_train=9000, sha256=dict(config=file_sha256(cfg), prior=file_sha256(prior), basis=file_sha256(WD.basis_file(prior)), file_lists=f and file_sha256(f))))
    path = tmp_path / 'joint.json'; path.write_text(json.dumps(dict(name='jointS_f0', version='S', fold=0, parts=parts)))
    train, val = TR.make_datasets(TR.get_parser().parse_args(['--mode', 'regress_fam', '--prediction_type', 'direct', '--ds', '1', '--augment_cubes', '--sequential_only', '--joint', str(path), '--data_root', data_root, '--save_dir', 'x'])); assert (len(train), len(val)) == (18000, 1600)
    for j, d in enumerate('FV'):
        ds = HFDSensorSim(data_root, 'train', load_config(N.spatial(d)[0]), prior_path=N.spatial(d)[1], symmetry=N.SYMMETRY[d], **REGRESS)
        if N.LISTS[d]:
            ds.img_list = load_file_lists(N.LISTS[d], data_root)[0]['train']
        assert train.img_list[9000 * j:9000 * (j + 1)] == ds.img_list; own[d] = ds
        for e in (0, 1):
            train.set_epoch(e); ds.set_epoch(e)
            for i in (0, 4321, 8999):
                a = train[9000 * j + i]; assert a.pop('dom') == j and same(a, ds[i])
    held = J.held_out(J.load_joint(str(path)), data_root); assert len(held) >= 200 + 176 + 118 and not held & {os.path.normpath(f) for f in train.img_list + val.img_list}
    assert max(os.path.basename(os.path.dirname(f)) for f in train.img_list[:9000] + val.img_list[:800]) <= 'P024'                     # no flower network sees the classes of the fresh cubes


# ----------------------------------------------------------------------------- the queue
def test_the_queue_makes_every_new_network_and_nothing_else():
    J_ = PQ.main_jobs(); names, outs = [j['name'] for j in J_], [j['out'] for j in J_]; new = [g for g in D6.groups() if D6.is_new(g)]; assert len(new) == 34 and len(set(names)) == len(set(outs)) == len(J_) == 4 * 34 + 18
    train = [n[6:] for n in names if n.startswith('train_')]; assert set(train) == {D6.run_name(g) for g in new} and names[:22] == ['train_' + D6.run_name(g) for g in new if g.version != '1'] and [n for n in names if n.startswith('train_')][22:] == names[-12:]
    by = {j['name']: j for j in J_}; checks = {PQ.check_file(g) for g in new if g.version in 'SP'}; assert len(checks) == 18
    for g in new:
        run = D6.run_name(g); t, ep, ck = (by[f'{k}_{run}'] for k in ('train', 'epoch', 'check')); assert ep['cmd'](2) == ['scripts/sensor/p6_select_epoch.py', '--groups', D6.name_of(g)] and ck['cmd'](2) == ep['cmd'](2) + ['--check_epoch', '21' if g.version == 'L' else '20']
        assert t['out'] in ep['needs'] and by[f'args_{run}']['out'] in ep['needs'] and checks <= set(t['needs']) if g.version == '1' else not checks & set(t['needs'])
        parts = {D6.part_file('D', w, D6.part_seed(g, w)) for w in D6.worlds_of(g)} if g.kind == 'D' else set(); assert parts <= set(ep['needs']) & set(ck['needs']) and all(p in outs or w in 'FV' for w in D6.worlds_of(g) for p in [D6.part_file('D', w, D6.part_seed(g, w))])
        assert (g.version in 'SP') == (D6.joint_file(g.version, int(g.where[1:]) if g.version in 'SP' else 0) in t['needs'])
    P = PQ.pilot_jobs(); assert [os.path.basename(os.path.dirname(j['out'])) for j in P[::2][:2]] == ['regress_fam_l1_jointP_f0_floor0.01_pilot', 'regress_fam_l1_jointP_f0_floor0.004_pilot'] and set(P[-1]['needs']) == {j['out'] for j in P[:-1]} | {D6.pilot_config(0, f) for f in D6.PILOT_FLOORS}


def test_every_training_is_phase_5s_with_the_named_differences():
    jobs = [j for j in PQ.main_jobs() + PQ.pilot_jobs() if j.get('train')]; assert len(jobs) == 36
    if not all(os.path.exists(j['ref']) for j in jobs):
        pytest.skip('no finished runs on this machine')
    PQ.refuse_other_arguments(jobs); seen = {}
    for j in jobs:
        a = vars(TR.get_parser().parse_args(j['cmd'](2)[1:])); ref = json.load(open(j['ref'])); d = CA.differences(a, ref, ()); name = j['name'][6:]; seen[name] = a; assert a['light_checkpoints'] and a['keep_last'] * a['save_every'] >= a['num_epochs'] and a['max_hours'] == 0 and a['resume'] == 'auto'
        kind = 'oral' if 'oral' in name else 'e300' if 'e300' in name else 'pilot' if 'pilot' in name else 'joint'; base = {'save_dir', 'max_hours', 'light_checkpoints', 'device'}
        assert set(d) - base == {'oral': {'sensor_config', 'prior', 'file_lists'}, 'e300': {'num_epochs', 'save_every', 'keep_epochs'}, 'joint': {'joint', 'sensor_config', 'prior'}, 'pilot': {'joint', 'sensor_config', 'prior', 'num_epochs'}}[kind] | ({'seed'} if a['seed'] != 42 else set()), name
        assert (a['mode'] == 'regress_fam') == bool(a.get('augment_cubes')) == bool(a.get('sequential_only')) and a.get('symmetry', 'square') == ('mirror' if kind == 'oral' or 'drive' in name else 'square')
    for g in D6.groups():
        if D6.is_new(g):
            a = seen[D6.run_name(g)]; assert a['seed'] == g.seed and a['num_epochs'] == D6.epochs_of(g) and len({e for e in range(1, a['num_epochs'] + 1) if TR.should_save(e, SimpleNamespace(**a))}) == 100
            assert (g.version in 'SP') == ('joint' in a) and (a['sensor_config'], a['prior']) == (D6.spatial(g.where) if g.version in '1L' else (a['joint'],) * 2) and (a['file_lists'] or None) == (D6.lists(g.where) if g.version in '1L' else None)
    assert [seen[PQ.pilot_run(f)]['num_epochs'] for f in D6.PILOT_FLOORS] == [5, 5]
    bad = dict(jobs[0], cmd=lambda g: [*jobs[0]['cmd'](g), '--lr', '0.001'])
    with pytest.raises(ValueError, match="'lr'"):
        PQ.refuse_other_arguments([bad])


def test_the_22_long_trainings_start_together_and_never_on_a_forbidden_gpu(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match='only the GPUs'):
        PQ.main(['--stage', 'main', '--gpus', '2', '7', '--log_dir', str(tmp_path)])
    if not os.path.exists(D6.joint_file('S', 0)):
        with pytest.raises(SystemExit, match='joint_S_f0.json'):
            PQ.main(['--stage', 'main', '--gpus', '2', '--log_dir', str(tmp_path)])
    move = lambda p: str(tmp_path / os.path.relpath(p, '/')); jobs = [dict(j, out=move(j['out']), needs=[move(n) for n in j['needs']]) for j in PQ.main_jobs()]; outs = {j['out'] for j in jobs}; live, started = {}, []
    for j in jobs:
        for n in j['needs']:
            if n not in outs and 'checkpoint_epoch_' not in n:
                os.makedirs(os.path.dirname(n), exist_ok=True); open(n, 'w').close()
        j['cmd'] = lambda g, j=j: [j['name'], j['out']]

    class Proc:
        def __init__(self, cmd, **k):
            self.name, self.out = cmd[1], cmd[2]; self.pid = 10 ** 7 + len(started); self.g = int(cmd[-1].split(':')[1]) if cmd[-1].startswith('cuda') else None; self.polls, self.returncode = 0, None; live[self.pid] = self.g; started.append((self.name, self.g, sum(g == self.g for g in live.values())))

        def poll(self):
            self.polls += 1; run = os.path.dirname(self.out); os.makedirs(run, exist_ok=True); long = self.name.startswith('train')
            if long and self.polls == 5:
                [open(os.path.join(run, f'checkpoint_epoch_{e}.pth'), 'w').close() for e in (20, 21)]
            if self.polls >= (20 if long else 2) and self.returncode is None:
                open(self.out, 'w').close(); live.pop(self.pid); self.returncode = 0
            return self.returncode
    monkeypatch.setattr(Q.subprocess, 'Popen', Proc); monkeypatch.setattr(Q.subprocess, 'run', lambda cmd, **k: SimpleNamespace(returncode=0, stdout='\n'.join(str(p) for p, g in live.items() if g == int(cmd[-1].split('=')[1]))))
    assert Q.run_queue(jobs, list(PQ.GPUS), str(tmp_path / 'log'), poll=0, per_gpu=5, alone=True) == [] and len(started) == len(jobs)
    order = [n for n, _, _ in started]; assert [n.startswith('train_') for n in order[:22]] == [True] * 22 and not any('oral' in n for n in order[:22]) and {g for _, g, _ in started[:22]} == set(PQ.GPUS)
    assert max(n for name, g, n in started if g is not None and name.startswith('train_')) <= 5 and max(n for _, g, n in started if g is not None) <= 6
    checks = [i for i, n in enumerate(order) if n.startswith('check_') and 'joint' in n]; assert max(checks) < min(i for i, n in enumerate(order) if n.startswith('train_') and 'oral' in n)


def test_a_crashed_check_is_repeated_a_verdict_is_not_and_the_queue_ends(tmp_path, monkeypatch):
    """Two trainings and their checks. The check of a crashes once and is repeated; that of b finds that b does not learn, which stays a failure; c dies twice, so what waits for it is
    given up. Nothing hangs."""
    f = lambda n: str(tmp_path / n / 'DONE'); ck = lambda n: str(tmp_path / n / 'checkpoint_epoch_20.pth'); chk = lambda n: str(tmp_path / n / 'check.json'); count = {}
    jobs = [dict(name=f'train_{n}', train=True, needs=[], out=f(n), cmd=lambda g: ['x']) for n in 'abc'] + [dict(name=f'check_{n}', small=True, needs=[ck(n)], out=chk(n), cmd=lambda g: ['x']) for n in 'abcd']
    jobs += [dict(name='train_d', train=True, needs=[chk(n) for n in 'abc'], out=f('d'), cmd=lambda g: ['x'])]
    for j in jobs:
        j['cmd'] = lambda g, j=j: [j['name'], j['out']]

    class Proc:
        def __init__(self, cmd, **k):
            self.name, self.out, self.pid = cmd[1], cmd[2], 10 ** 7 + sum(count.values()); count[self.name] = count.get(self.name, 0) + 1

        def poll(self):
            ok = self.name != 'train_c' and not (self.name == 'check_a' and count['check_a'] == 1); os.makedirs(os.path.dirname(self.out), exist_ok=True)
            if ok:
                [open(p, 'w').close() for p in [self.out] + [os.path.join(os.path.dirname(self.out), 'checkpoint_epoch_20.pth')] * self.name.startswith('train')]
            self.returncode = 0 if ok and self.name != 'check_b' else 1; return self.returncode
    monkeypatch.setattr(Q.subprocess, 'Popen', Proc); monkeypatch.setattr(Q.subprocess, 'run', lambda cmd, **k: SimpleNamespace(returncode=0, stdout=''))
    assert sorted(Q.run_queue(jobs, [2], str(tmp_path / 'log'), poll=0, per_gpu=1, alone=True)) == ['check_b', 'train_c']
    assert count == dict(train_a=1, train_b=1, train_c=2, check_a=2, check_b=1)
