"""The trainings of Phase 6 (spec 2026-12-23 one-model-three-datasets, section 5) and what is made of them before a test cube is read. Every training is the command of Phase 5
(queue_wiener_diffusion.training) with the substitutions in command(); its arguments are compared with those of Phase 5's run before the queue starts and after the run ends.

  --stage pilot   the floor of the pooled regressor: two runs of D_P on fold 0, 5 epochs each, and the decision (p6_floor_pilot.py). The final pooled configs and the joint
                  jsons of version P are made from it by hand (p6_make_fields.py) before the main stage.
  --stage main    34 trainings: the 18 joint ones and the 4 controls with 300 epochs start at once (22 on five GPUs: --per_gpu 5), the 12 oral specialists when every joint run
                  has had its check at epoch 20. Beside them the cube-mean parts, that check for every run (p6_select_epoch.py --check_epoch) and the choice of its epoch.

Each GPU holds up to --per_gpu trainings and one of the small jobs besides, so that a check comes soon after its checkpoint also when few GPUs are free. The queue can be
stopped and started again at any time: trainings go on without it and are recognised.

The control saves every third epoch, so that it has as many checkpoints to choose from as the others; its check is at epoch 21. No calibration or test cube is read. Freeze,
evaluation and report are started by hand. Run it from a frozen export:

    nohup python scripts/sensor/p6_queue.py --stage main --gpus 2 3 4 5 6 --per_gpu 5 --log_dir <dir> &
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import main_2d_residual_fsdp as TR  # noqa: E402
from data_loader.joint_sensor_sim import FRESH_TESTS  # noqa: E402
from model.wiener_diffusion import basis_file  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor import queue_wiener_diffusion as W  # noqa: E402
from scripts.sensor.check_run_args import differences  # noqa: E402
from scripts.sensor.p6_floor_pilot import pilot_file, pilot_run  # noqa: E402
from scripts.sensor.p6_select_epoch import epoch_file  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402

GPUS = (2, 3, 4, 5, 6)                           # the others belong to other projects or are kept free
KIND = dict(B='B_W', D='D_WA')
JOINT = ('joint', 'sensor_config', 'prior')      # --joint sets the other two
FREE = {'1': ('seed', 'sensor_config', 'prior', 'file_lists'), 'L': ('num_epochs', 'save_every', 'keep_epochs'), 'S': ('seed',) + JOINT, 'P': ('seed',) + JOINT}
ALWAYS = ('save_dir', 'device', 'max_hours', 'light_checkpoints')
done = lambda run: os.path.join(Q.run(run), 'DONE')


def like(g):
    """The dataset of Phase 5 whose run this one repeats with other data: oral patches are listed in a file and mirrored, as HSI-Drive's."""
    return g.where if g.version == 'L' else 'V' if g.version == '1' else 'F'


def put(cmd, option, *values):
    i = cmd.index(option); assert all(not v.startswith('--') for v in cmd[i + 1:i + 1 + len(values)]); cmd[i + 1:i + 1 + len(values)] = values


def joint(cmd, path):
    """--joint in place of the config and the prior of one dataset."""
    i = cmd.index('--sensor_config'); assert cmd[i + 2] == '--prior'; cmd[i:i + 4] = ['--joint', path]


def command(g):
    c = W.training(like(g), KIND[g.kind], g.seed); put(c, '--save_dir', Q.run(D6.run_name(g))); put(c, '--max_hours', '0')          # no cap: five share a GPU
    if g.version == '1':
        (cfg, prior), lists = D6.spatial(g.where), D6.lists(g.where); put(c, '--sensor_config', cfg); put(c, '--prior', prior); put(c, '--file_lists', lists)
    elif g.version == 'L':
        put(c, '--num_epochs', str(D6.epochs_of(g))); put(c, '--save_every', '3'); put(c, '--keep_epochs', '75', '150', '300')
    else:
        joint(c, D6.joint_file(g.version, int(g.where[1:])))
    return c + ['--light_checkpoints']


def pilot_command(floor):
    c = W.training('F', KIND['D'], D6.POOLED_SEEDS[0][0]); put(c, '--save_dir', Q.run(pilot_run(floor))); put(c, '--max_hours', '0'); put(c, '--num_epochs', '5')
    joint(c, D6.joint_file('P', 0, floor)); return c + ['--light_checkpoints']


def world_files(w):
    return [*D6.spatial(w), basis_file(D6.spatial(w)[1])] + ([] if w == 'F' else [D6.lists(f'O{w[1]}' if w[0] == 'P' else w)])


def train_jobs(run, cmd, needs, dom, kind, free):
    """(the training, the check of its arguments); dom, kind: Phase 5's run it is compared with."""
    ref, allow = E.run_name(dom, KIND[kind], 42), ALWAYS + free; path = os.path.join(Q.run(ref), 'args.json')
    return dict(name=f'train_{run}', needs=needs, out=done(run), train=True, cmd=lambda g: cmd, ref=path, allow=allow), args_check_job(run, ref, allow)


def check_at(g):
    return 21 if g.version == 'L' else 20        # the control's first checkpoint from epoch 20 on


def check_file(g):
    return os.path.join(Q.run(D6.run_name(g)), f'check_epoch{check_at(g)}.json')


def pilot_jobs():
    J = [j for f in D6.PILOT_FLOORS for j in train_jobs(pilot_run(f), pilot_command(f), [D6.joint_file('P', 0, f), *FRESH_TESTS], 'F', 'D', FREE['P'] + ('num_epochs',))]
    return J + [dict(name='floor_pilot', needs=[j['out'] for j in J] + [D6.pilot_config(0, f) for f in D6.PILOT_FLOORS], out=pilot_file(), cmd=lambda g: ['scripts/sensor/p6_floor_pilot.py'])]


def main_jobs():
    new = [g for g in D6.groups() if D6.is_new(g)]; long = [g for g in new if g.version in 'SPL']; short = [g for g in new if g.version == '1']
    joint_checks = [check_file(g) for g in new if g.version in 'SP']; trainings, after, checks = {}, [], []
    for g in new:
        run, sel = D6.run_name(g), ['scripts/sensor/p6_select_epoch.py', '--groups', D6.name_of(g)]
        needs = world_files(g.where) if g.version in '1L' else [D6.joint_file(g.version, int(g.where[1:])), *FRESH_TESTS]
        trainings[g], check = train_jobs(run, command(g), needs + (joint_checks if g.version == '1' else []), like(g), g.kind, FREE[g.version])
        parts = [D6.part_file('D', w, D6.part_seed(g, w)) for w in D6.worlds_of(g)] if g.kind == 'D' else []      # the regressor's epoch belongs to it and its part
        checks.append(dict(name=f'check_{run}', small=True, needs=[os.path.join(Q.run(run), f'checkpoint_epoch_{check_at(g)}.pth'), *parts], out=check_file(g),
                           cmd=lambda x, c=[*sel, '--check_epoch', str(check_at(g))]: c))
        after += [check, dict(name=f'epoch_{run}', small=True, needs=[done(run), check['out'], *parts], out=epoch_file(g), cmd=lambda x, c=sel: c)]
    cube_mean = [dict(name='part_' + os.path.basename(D6.part_file(k, w, s))[:-3], small=True, needs=world_files(w), out=D6.part_file(k, w, s),
                      cmd=lambda x, c=['scripts/sensor/p6_parts.py', '--kind', k, '--world', w, '--seed', str(s)]: c) for k, w, s in D6.parts()]
    return [trainings[g] for g in long] + checks + after + cube_mean + [trainings[g] for g in short]


def refuse_other_arguments(jobs):
    """Every training's command, read by the trainer's own parser, must have the arguments of Phase 5's run except the ones that may differ."""
    for j in jobs:
        if j.get('train'):
            a = TR.get_parser().parse_args(j['cmd'](None)[1:]); TR.check_mode_args(a)
            with open(j['ref']) as f:
                bad = differences(vars(a), json.load(f), j['allow'])
            if bad:
                raise ValueError(f"{j['name']} differs from {j['ref']}: {bad}")


def main(argv=None):
    ap = Q.get_parser(__doc__); ap.add_argument('--stage', required=True, choices=('pilot', 'main')); ap.add_argument('--per_gpu', type=int, default=5)
    a = ap.parse_args(argv); J = dict(pilot=pilot_jobs, main=main_jobs)[a.stage]()
    if a.list:
        return Q.list_jobs(J)
    if set(a.gpus) - set(GPUS):
        raise SystemExit(f'only the GPUs {GPUS} may be used, got {a.gpus}')
    made = {j['out'] for j in J} | {os.path.join(os.path.dirname(j['out']), f'checkpoint_epoch_{n}.pth') for j in J if j.get('train') for n in (20, 21)}
    missing = sorted({n for j in J for n in j['needs'] if n not in made and not os.path.exists(n)} | {f for j in J if j.get('train') for f in [j['ref']] if not os.path.exists(f)})
    if missing:
        raise SystemExit('nothing is started, these inputs do not exist:\n  ' + '\n  '.join(missing))
    refuse_other_arguments(J)
    return Q.run_queue(J, a.gpus, a.log_dir, a.poll, a.per_gpu, alone=True)


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
