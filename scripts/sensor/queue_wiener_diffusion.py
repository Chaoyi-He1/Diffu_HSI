"""The trainings of section 4 of the Wiener-centred diffusion spec (2026-12-22, ruling 13): every method with the seeds of eval_wiener_diffusion.SEEDS on both datasets, D_WR on flowers. For every run also
the check of its arguments, its epoch on the clean monitoring cubes and, for a regressor, the epoch together with its cube-mean part; and the cube-mean parts of the new seeds. No calibration or test cube is
read. What follows (freeze, evaluation, report) is started by hand. Run it from a frozen export. PROBES (ruling 14): D_WA and D_WR of seed 42 trained on sequential readings only.

    nohup python scripts/sensor/queue_wiener_diffusion.py --gpus 2 3 4 5 6 --per_gpu 3 --log_dir <dir> &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402
from scripts.sensor.queue_spatial_baseline import SCHEDULE, pair  # noqa: E402
from scripts.sensor.select_epoch_clean import epoch_file  # noqa: E402

LOSS = dict(B_W=['uncond_w3', 'x0', 'l2'], D=['regress_fam', 'direct', 'l1'])
FREE = ('seed', 'save_dir', 'device', 'max_hours')             # what may differ from the run with seed 42 of the same method, or from D_W's
TURNS = dict(F=[], V=['--symmetry', 'mirror'])                 # flowers: 'square', the default


def options(dom, kind):
    """(arguments besides the shared ones, reference run, arguments that may differ from it)"""
    turns = TURNS[dom]; assert N.SYMMETRY[dom] == (turns[1] if turns else 'square')
    if kind == 'B_W':
        return turns, E.run_name(dom, 'B_W', 42), FREE
    aug, rand = E.OPTIONS[kind]
    return (['--augment_cubes', *turns] if aug else []) + (['--random_sensor'] if rand else []), N.dw_run(dom, 42), FREE + (('augment_cubes', 'symmetry') if aug else ()) + (('random_sensor',) if rand else ())


def run_of(dom, kind, seed, seq=False):
    """The run's name; seq: the probe of ruling 14, the same regressor trained on sequential readings only."""
    r = E.run_name(dom, kind, seed)
    return r.replace(f'_s{seed}_', f'seq_s{seed}_') if seq else r


def training(dom, kind, seed, seq=False):
    r = run_of(dom, kind, seed, seq); more, _, _ = options(dom, kind); more = [*more, *(['--sequential_only'] if seq else [])]; s = list(SCHEDULE)
    for k, v in zip(('--mode', '--prediction_type', '--loss_type'), LOSS['B_W' if kind == 'B_W' else 'D']):
        s[s.index(k) + 1] = v
    s[s.index('--max_hours') + 1] = '48'                       # several share a GPU
    return ['main_2d_residual_fsdp.py', *s, '--seed', str(seed), *pair(N.spatial(dom)), '--save_dir', Q.run(r), *([] if N.LISTS[dom] is None else ['--file_lists', N.LISTS[dom]]), *more]


def jobs():
    J, parts = [], {}
    new, old = (('F', 'D_WR'), ('F', 'D_WA'), ('V', 'D_WA')), (('F', 'B_W'), ('V', 'B_W'), ('F', 'D_W'), ('V', 'D_W'))
    # the probes first, their result may change what is run of the methods they stand for, so those come last
    for group, seq in ((new, True), (old, False), (new, False)):
        for dom, kind, seed in [(d, k, s) for s in E.SEEDS['F'] for d, k in group if s in E.SEEDS[d] and (s == 42 or not seq)]:
            r = run_of(dom, kind, seed, seq); done = os.path.join(Q.run(r), 'DONE'); _, ref, allow = options(dom, kind); part = E.cube_mean_file(dom, kind, seed)
            allow = allow + (('sequential_only',) if seq else ())
            J.append(dict(name=f'train_{r}', needs=list(N.spatial(dom)), out=done, train=True, cmd=lambda g, a=(dom, kind, seed, seq): training(*a)))
            check = args_check_job(r, ref, allow); J.append(check); sel = ['scripts/sensor/select_epoch_clean.py', '--dom', dom, '--runs', r]
            J.append(dict(name=f'epoch_{r}', needs=[done, check['out']], out=epoch_file(r), cmd=lambda g, sel=sel: sel))
            if kind != 'B_W':
                J.append(dict(name=f'epoch_cm_{r}', needs=[done, check['out'], part], out=epoch_file(r, True), cmd=lambda g, sel=sel: [*sel, '--with_part']))
            script = ['train_cube_mean.py'] if kind == 'B_W' else ['train_cube_mean_regressor.py', '--sensors', 'random' if kind == 'D_WR' else 'device1']      # D_W and D_WA share theirs
            parts[part] = dict(name='part_' + os.path.basename(part)[:-3], needs=[N.spatial(dom)[1]], out=part,
                               cmd=lambda g, a=['scripts/sensor/' + script[0], *script[1:], '--dom', dom, '--seed', str(seed)]: a)
    return list(parts.values()) + J


def main(argv=None):
    ap = Q.get_parser(__doc__); ap.add_argument('--per_gpu', type=int, default=2)
    a = ap.parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs())
    Q.run_queue(jobs(), a.gpus, a.log_dir, a.poll, a.per_gpu)


if __name__ == '__main__':
    main()
