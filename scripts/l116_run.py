"""Seal A-only policies for eight independent FIT family assignments."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l115_run import BLOCKS, contrasts, fold, inputs, partition
from l115_score import verified
from l116_moves import ARMS, directions, geometry, select, verify

SEEDS = list(range(11600, 11608))
PARENT = '3556f2fbb45003ea36037cb3517669f0167b46484d669cd6eada2c6065b2b259'


def config():
    names = ('l1-16-joint.md', 'l116_moves.py', 'l116_run.py')
    return dict(parent=PARENT, seeds=SEEDS, arms=list(ARMS),
                source='7181e7c9651c7cd1ffa4d38e5b0e615acec993f5',
                files={k: digest(Path(__file__).with_name(k)) for k in names})


def load():
    with chdir('../exchange-v115'):
        check(digest(OUT / 'report.json') == PARENT, 'Parent drift')
        f = verified()
        src, fit, db, docs, lex = inputs()
        check(np.array_equal(f['q'], fit['strength']), 'Query drift')
        return f, db, contrasts(src, fit, db, docs, lex)


def proposal_bank(seed, count):
    rng = np.random.default_rng(seed + 116000)
    bank = []
    for _ in range(count):
        cycle = rng.permutation(8)
        perm = np.empty(8, int)
        perm[cycle] = np.roll(cycle, 1)
        bank.append((directions(rng), perm))
    return bank


def choose_fold(q, geom, sample, bank, mask):
    cap, m, limit, ids = geom
    delta = np.empty((len(q), len(ARMS), 64))
    stats = np.empty((*delta.shape[:2], 2))
    active = np.empty(len(q), bool)
    for n, (sl, diff, lex, families) in enumerate(sample):
        use = mask[sl]
        result = select(q[n], cap[n], m[n], limit[n], ids[n], diff[use],
                        lex[use], families[use], *bank[n])
        delta[n], stats[n], active[n] = result
    verify(q, delta, m, limit, active)
    return dict(delta=delta.astype('f2'), stats=stats.astype('i'), active=active)


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Previous attempt')
    f, db, sample = load()
    q = f['q']
    geom = geometry(q)
    bind(OUT / 'lock.json', config())
    path = OUT / 'fixed.npz'
    np.savez_compressed(path, **f, m=geom[1], limit=geom[2], slots=geom[3])
    files, metrics = {path.name: digest(path)}, {}
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.16 Matched transport',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    start = time.monotonic()
    try:
        task.connect(config())
        for rep, seed in enumerate(SEEDS):
            sample_bank = proposal_bank(seed, len(q))
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                mask = fold(db, bucket, owner, k)
                values = choose_fold(q, geom, sample, sample_bank, mask)
                ix = rep * len(BLOCKS) + k
                path = OUT / f'actions-{ix}.npz'
                check(not path.exists(), 'Existing decisions')
                np.savez_compressed(path, **values, ix=np.flatnonzero(owner == k))
                files[path.name] = digest(path)
                for arm, (g, h) in zip(ARMS, values['stats'].sum(0), strict=True):
                    val = float(g - h) / mask.sum()
                    metrics.setdefault('a_net-' + arm, []).append(val)
                    task.get_logger().report_scalar('a_net', arm, val, iteration=ix)
                print(ix + 1, 'of 48', round(time.monotonic() - start, 1))
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'selection.json', dict(lock=digest(OUT / 'lock.json'), files=files, trace=trace,
                                      metrics=metrics, seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
