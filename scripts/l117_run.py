"""Cross-fit L1.17 step learners and seal actions before B scoring."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l116_run import load
from l116_score import verified
from l117_steps import BLOCKS, FOLDS, RIDGE, SEEDS, decide, partition, pools, prepare

PARENT = 'e0b65f0315e310bb1db34511a0e7a80453e54ecc580afc07ad1738ef557bbb50'


def config():
    names = ('l1-17-step.md', 'l117_steps.py', 'l117_run.py')
    return dict(parent=PARENT, source='3eef0f40a7a964796b8423e35ea18c304b04c876', seeds=SEEDS,
                blocks=FOLDS, ridge=RIDGE,
                files={k: digest(Path(__file__).with_name(k)) for k in names})


def inputs():
    with chdir('../joint-v116'):
        check(digest(OUT / 'report.json') == PARENT, 'Parent drift')
        f = verified()
        old, db, sample = load()
    for k in old:
        check(np.array_equal(old[k], f[k]), 'Feature drift: ' + k)
    check(np.array_equal(f['group'][f['row']], np.repeat(f['g'], 2)), 'Group mismatch')
    check(np.array_equal(f['ids'][f['row']], db['edges'][:, :2].ravel()), 'Reversal order')
    data = prepare(f['q'], sample)
    check(np.array_equal(f['ids'][data['row']], db['pairs'][:, 0]), 'Pair order')
    return f, db, data


def blocks(f):
    linked = f['links'][f['group']]
    return np.random.default_rng(117).integers(FOLDS, size=linked.max() + 1)[linked]


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Existing run')
    f, db, data = inputs()
    block = blocks(f)
    original = np.random.default_rng(117).integers(FOLDS, size=f['group'].max() + 1)[f['group']]
    bind(OUT / 'lock.json', config())
    path = OUT / 'fixed.npz'
    np.savez_compressed(path, block=block, original=original, **f)
    files, metrics = {path.name: digest(path)}, {}
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.17 Steps on held families',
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
                out = decide(data, f['q'], split, block, 117000 + i, original)
                path = OUT / f'steps-{i}.npz'
                check(not path.exists(), 'Existing actions')
                np.savez_compressed(path, ix=np.flatnonzero(owner == k), **out)
                files[path.name] = digest(path)
                steps = out['choice'][:, 0]
                values = dict(eligible=out['eligible'], valid=out['valid'], changes=out['changed'],
                              half=steps == 1, full=steps == 2, rule=out['rule'] > 0)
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
