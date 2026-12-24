"""scripts/wandb_mirror.py: log parsing, restart without duplicates, and that no path or account name is sent."""
import json
import os
from types import SimpleNamespace

from scripts import wandb_mirror as WM


class FakeRun:
    def __init__(self, step=0):
        self.rows, self.url, self.step, self.code = [], None, step, None

    def define_metric(self, *a, **k):
        pass

    def log(self, row, step):
        self.rows.append((step, dict(row)))

    def finish(self, exit_code=0):
        self.code = exit_code


class FakeWandb:
    Settings = staticmethod(lambda **k: k)

    def __init__(self, step=0):
        self.run, self.kw = FakeRun(step), None

    def init(self, **kw):
        self.kw = kw
        return self.run


def _run(tmp_path, epochs=2, done=False, tail=''):
    d = tmp_path / 'runs' / 'r1'; d.mkdir(parents=True, exist_ok=True)
    (d / 'args.json').write_text(json.dumps(dict(mode='uncond', lr=1e-4, seed=42, data_root='/secret/user/data', save_dir='/secret/user/x',
                                                 prior='/secret/user/p.npz', file_lists='/secret/user/lists_drive.json')))
    lines = ['Loading'] + [f'[epoch {e}] step {s}/10 loss 0.{e}{s} lr 1.00e-04' for e in range(1, epochs + 2) for s in (0, 5)]
    (d / 'run.log').write_text('\n'.join(lines) + '\n' + tail)
    (d / 'train_log.jsonl').write_text(''.join(json.dumps(dict(epoch=e, steps=10, loss=1 / e, lr=1e-4, val_loss=[None, 0.5, 0.7][e])) + '\n'
                                               for e in range(1, epochs + 1)))
    (d / 'pid').write_text(str(os.getpid()))
    if done:
        (d / 'DONE').write_text('2')
    return d


def _args(tmp_path, *extra):
    return ['--runs', 'r1', '--runs_dir', str(tmp_path / 'runs'), '--dir', str(tmp_path / 'w'), '--once', *extra]


def test_steps_are_global_ordered_and_a_half_written_line_waits(tmp_path):
    d = _run(tmp_path, tail='[epoch 3] step 9/10 loss 0.1 lr 1')
    ev = WM.events(str(d)); steps = [s for s, _ in ev]
    assert steps == [1, 6, 10, 11, 16, 20, 21, 26]
    row = dict(ev)
    assert row[10] == {'epoch/train_loss': 1.0, 'epoch/lr': 1e-4, 'epoch/val_loss': 0.5, 'epoch/best_val_loss': 0.5, 'epoch': 1}
    assert row[11]['train/loss'] == 0.20 and row[11]['epoch'] == 1
    assert row[20]['epoch/val_loss'] == 0.7 and row[20]['epoch/best_val_loss'] == 0.5


def test_mirror_sends_no_paths_and_resumes_without_duplicates(tmp_path):
    _run(tmp_path); w = FakeWandb()
    WM.main(_args(tmp_path), wandb=w)
    assert 'secret' not in json.dumps({k: v for k, v in w.kw.items() if k != 'dir'}) and w.kw['config']['data'] == 'drive'
    assert w.kw['id'] == 'r1' and w.kw['resume'] == 'allow' and [s for s, _ in w.run.rows] == [1, 6, 10, 11, 16, 20, 21, 26]
    again = FakeWandb(step=17)                   # W&B's run.step is the next step it expects
    WM.main(_args(tmp_path), wandb=again)
    assert [s for s, _ in again.run.rows] == [20, 21, 26]


def test_finished_dead_and_not_yet_started_runs(tmp_path):
    d = _run(tmp_path, done=True); w = FakeWandb()
    WM.main(_args(tmp_path), wandb=w); assert w.run.code == 0
    (d / 'DONE').unlink(); (d / 'pid').write_text('999999999')
    w = FakeWandb(); WM.main(_args(tmp_path), wandb=w); assert w.run.code == 1
    w = FakeWandb(); args = _args(tmp_path); args[1] = 'later'
    WM.main(args, wandb=w); assert w.kw is None


def test_a_joint_run_shows_its_name_and_the_loss_of_every_dataset(tmp_path):
    (tmp_path / 'args.json').write_text(json.dumps(dict(args=dict(mode='uncond_w3', seed=42, joint='/secret/joint_S_f0.json', sensor_config='/secret/joint_S_f0.json'))))
    (tmp_path / 'train_log.jsonl').write_text(json.dumps(dict(epoch=1, steps=10, loss=1.0, val_loss=0.5, val_loss_F=0.4, val_loss_O0=0.6)) + '\n')
    assert WM.config_of(str(tmp_path)) == dict(mode='uncond_w3', seed=42, data='joint_S_f0')
    row = dict(WM.events(str(tmp_path)))[10]; assert (row['epoch/val_loss'], row['epoch/val_loss_F'], row['epoch/val_loss_O0']) == (0.5, 0.4, 0.6)
