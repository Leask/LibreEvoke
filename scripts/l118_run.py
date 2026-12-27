"""Fit signed preference heads. Retain decisions before B replay."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l117_run import blocks, inputs as load
from l117_score import verified
from l117_steps import BLOCKS, FOLDS, RIDGE, partition, pools
from l118_sign import select

SEEDS = list(range(11800, 11808))
PARENT = 'd0208845809a8d9175fdde06ca9c8b322450a305b4e71d0b45992b95155255f8'


def config():
    names = ('l1-18-sign.md', 'l118_sign.py', 'l118_run.py')
    return dict(parent=PARENT, source='86b502e656d70715591e00ab6f0817d6a7b6a990', seeds=SEEDS,
                blocks=FOLDS, ridge=RIDGE,
                files={k: digest(Path(__file__).with_name(k)) for k in names})


def inputs():
    with chdir('../step-v117'):
        check(digest(OUT / 'report.json') == PARENT, 'Parent drift')
        fixed = verified()
        f, db, data = load()
    for k in f:
        check(np.array_equal(f[k], fixed[k]), 'Feature drift: ' + k)
    check(np.array_equal(blocks(f), fixed['block']), 'Group drift')
    data['families'] = db['family'][db['pairs'][:, 1:]]
    return fixed, db, data


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Existing run')
    f, db, data = inputs()
    bind(OUT / 'lock.json', config())
    path = OUT / 'fixed.npz'
    np.savez_compressed(path, **f)
    files, metrics = {path.name: digest(path)}, {}
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.18 Cross-pool atom direction',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    start = time.monotonic()
    try:
        task.connect(config())
        for rep, seed in enumerate(SEEDS):
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                i = rep * len(BLOCKS) + k
                split = pools(db, bucket, owner, seed, k)
                out = select(data, f['q'], split, f['block'], 118000 + i)
                path = OUT / f'sign-{i}.npz'
                check(not path.exists(), 'Existing actions')
                np.savez_compressed(path, ix=np.flatnonzero(owner == k), **out)
                files[path.name] = digest(path)
                state = out['state']
                d, v = out['pred'][:, 0].T
                values = dict(eligible=state >= 2, quiet=state == 2, stay=state == 6,
                              move=state == 7, reverse=d < 0., active=v + abs(d) > 0.)
                for name, v in values.items():
                    value = float(v.mean())
                    metrics.setdefault('rate-' + name, []).append(value)
                    task.get_logger().report_scalar('rate', name, value, iteration=i)
            print(rep + 1, 'of', len(SEEDS), round(time.monotonic() - start, 2))
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'selection.json', dict(files=files, lock=digest(OUT / 'lock.json'),
                                      trace=trace, seconds=time.monotonic() - start,
                                      metrics=metrics))


if __name__ == '__main__':
    main()
