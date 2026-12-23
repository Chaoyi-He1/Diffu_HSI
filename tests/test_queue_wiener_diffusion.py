"""The training queue of section 4 of the Wiener-centred diffusion spec, and several own jobs per GPU in run_queue."""
import json
import os
from types import SimpleNamespace

import pytest

import main_2d_residual_fsdp as TR
from scripts.sensor import check_run_args as CA
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import queue_phase3cd as Q
from scripts.sensor import queue_wiener_diffusion as W


def test_every_network_of_section_4_is_made_and_nothing_else():
    J = W.jobs(); names = [j['name'] for j in J]; outs = {j['out'] for j in J}; assert len(set(names)) == len(names) == len(outs)
    want = {(d, *E.parse_group(g)) for d in 'FV' for g in E.groups_of(d, 'device1_60') if g != 'classical'}; assert len(want) == 35 and E.SEEDS == dict.fromkeys('FV', (42, 43, 44, 45, 46))
    for d, kind, seed in want:
        r = E.run_name(d, kind, seed); assert {f'train_{r}', f'args_{r}', f'epoch_{r}'} <= set(names) and (f'epoch_cm_{r}' in names) == (kind != 'B_W') and E.cube_mean_file(d, kind, seed) in outs
    assert {n[6:] for n in names if n.startswith('train_')} == {E.run_name(*w) for w in want} and names.index('train_uncond_w3_flower_s46_b64') < names.index('train_regress_fam_l1_flower_spatial_augseq_s42_b64') and sum(n.startswith('part_') for n in names) == 25
    made = {n for j in J for n in j['needs'] if n not in outs}; assert made == {f for d in 'FV' for f in W.N.spatial(d)}        # everything else is an output of the queue


@pytest.mark.parametrize('dom,kind', [(d, k) for d in 'FV' for k in ('B_W', *E.KINDS[d])])
def test_the_trainings_are_what_the_evaluation_asks_for(dom, kind, tmp_path):
    parse = lambda seed: TR.get_parser().parse_args(W.training(dom, kind, seed)[1:]); a = parse(45); TR.check_mode_args(a); on = TR.training_options(a)
    assert a.seed == 45 and a.num_epochs == 100 and a.save_every == a.val_every == 1 and a.keep_last == 100 and os.path.basename(a.save_dir) == E.run_name(dom, kind, 45)
    assert a.prior == W.N.spatial(dom)[1] and a.sensor_config == W.N.spatial(dom)[0] and bool(a.file_lists) == (dom == 'V') and a.sensor_device == 'device1'
    if kind == 'B_W':
        assert (a.mode, a.prediction_type, a.loss_type) == ('uncond_w3', 'x0', 'l2') and getattr(a, 'symmetry', 'square') == E.N.SYMMETRY[dom] and not on
    else:
        aug, rand, seq = E.OPTIONS[kind]; assert (a.mode, a.loss_type) == ('regress_fam', 'l1') and tuple(bool(on.get(f)) for f in E.FLAGS) == (aug, rand, seq) and seq == (kind == 'D_WA')
        assert on.get('symmetry', 'square') == (E.N.SYMMETRY[dom] if aug else 'square') and hasattr(a, 'symmetry') == (aug and dom == 'V')
    # the check of the arguments lets only the intended ones differ from the finished run
    _, ref, allow = W.options(dom, kind); ref = os.path.join(Q.run(ref), 'args.json')
    if not os.path.exists(ref):
        pytest.skip('no finished run on this machine')
    ref = json.load(open(ref)); extra = {'symmetry', *E.FLAGS} & set(allow); assert CA.differences(vars(a), ref, allow) == {}
    assert set(CA.differences(vars(a), ref, W.FREE)) == {k for k in extra if hasattr(a, k)}
    assert CA.differences(dict(vars(a), lr=1.0), ref, allow)


def test_d_wa_is_the_recipe_of_the_probes_and_a_mixed_run_is_refused(monkeypatch):
    """Ruling 15: D_WA is trained on sequential readings only (its seed 42 is the probe of ruling 14); D_W and D_WR are not."""
    assert [E.run_name(d, k, 42) for d, k in (('F', 'D_WA'), ('V', 'D_WA'), ('F', 'D_WR'))] == [f'regress_fam_l1_{r}_s42_b64' for r in ('flower_spatial_augseq', 'drive_spatial_augseq', 'flower_spatial_rand')]
    asked = []; monkeypatch.setattr(E, 'small_networks', lambda *a: (None, dict(sha256='p'))); monkeypatch.setattr(E, 'selected', lambda *a: 7); monkeypatch.setattr(E, 'training_sha', lambda c: 'c')
    monkeypatch.setattr(E, 'checkpoint', lambda world, run, epoch, want: asked.append(want) or ('ck', dict(mode='regress_fam')))
    for kind in ('D_W', 'D_WA', 'D_WR'):
        E.group_files(SimpleNamespace(dom='F', cfg=None), f'{kind}_s42')
    assert [w['sequential_only'] for w in asked] == [False, True, False]


def test_two_own_jobs_share_a_gpu_and_a_foreign_process_keeps_new_ones_away(tmp_path, monkeypatch):
    live, seen = {}, []; foreign = {3: [999]}

    class Proc:
        def __init__(self, cmd, **k):
            self.pid = 100 + len(seen); self.g = int(cmd[-1].split(':')[1]); self.out, self.left = cmd[1], 2; live[self.pid] = self.g; seen.append((self.g, [p for p, g in live.items() if g == self.g])); self.returncode = None

        def poll(self):
            self.left -= 1
            if self.left < 0 and self.returncode is None:
                open(self.out, 'w').close(); live.pop(self.pid); self.returncode = 0
            return self.returncode

    def smi(cmd, **k):
        g = int(cmd[-1].split('=')[1]); return SimpleNamespace(returncode=0, stdout='\n'.join(map(str, [p for p, x in live.items() if x == g] + foreign.get(g, []))))
    monkeypatch.setattr(Q.subprocess, 'Popen', Proc); monkeypatch.setattr(Q.subprocess, 'run', smi)
    todo = [dict(name=str(i), needs=[], out=str(tmp_path / f'o{i}'), cmd=lambda g, i=i: [str(tmp_path / f'o{i}')]) for i in range(9)]
    assert Q.run_queue(todo, [2, 3, 4], str(tmp_path / 'log'), poll=0, per_gpu=2) == [] and len(seen) == 9
    assert {g for g, _ in seen} == {2, 4} and max(len(p) for _, p in seen) == 2 and [g for g, _ in seen[:4]] == [2, 4, 2, 4]
    assert Q.free(2) and not Q.free(3) and Q.free(3, [999])
    # a training that an earlier queue started and that is alive keeps its place, and its GPU stays usable
    seen.clear(); (tmp_path / 'runA').mkdir(); (tmp_path / 'runA' / 'pid').write_text(str(os.getpid())); monkeypatch.setattr(Q, 'alive', lambda path, name: name == 'runA' and not os.path.exists(tmp_path / 'runA' / 'DONE'))
    live[os.getpid()] = 2; foreign[4] = [998]; old = dict(name='A', needs=[], out=str(tmp_path / 'runA' / 'DONE'), train=True, cmd=lambda g: pytest.fail('started twice'))
    todo = [old] + [dict(name=f'n{i}', needs=[], out=str(tmp_path / f'n{i}'), cmd=lambda g, i=i: [str(tmp_path / f'n{i}')]) for i in range(3)]; tick = iter(range(100))
    monkeypatch.setattr(Q.time, 'sleep', lambda s: (tmp_path / 'runA' / 'DONE').write_text('') if next(tick) == 12 else None)
    assert Q.run_queue(todo, [2, 3, 4], str(tmp_path / 'log'), poll=0, per_gpu=2) == [] and [g for g, _ in seen] == [2, 2, 2] and max(len(p) for _, p in seen) == 2
