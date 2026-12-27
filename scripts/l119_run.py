"""Train all scheduled residual policies and seal before any B outcomes."""

from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l117_steps import BLOCKS, FOLDS, RIDGE, partition, pools
from l118_run import inputs
from l119_residual import ARMS, VIEWS, select

SEEDS = [list(range(start, start + 8)) for start in (11900, 11920)]
PARENT = {
    'results/report.json': '5d87a81697c8841fa94585e53d00b53270eb1bae096654229d637e37f604f49e',
    'identity/report.json': 'cba8d2e9b4cffbd12538b554e9a91787d60b4d793106913ed3f43421d3ce712e',
    'identity/gap.json': '2e17255f42d95cc32288a7884f56f2665a492817324afdc3a8906dc9b3b84e3a',
}


def config():
    files = ['l1-19-residual.md', 'l119_residual.py', 'l119_run.py']
    return dict(parent=PARENT, source='335f057ff9ca7654b46818a259993de61dd8e61b',
                seeds=SEEDS, blocks=FOLDS, ridge=RIDGE, views=len(VIEWS), arms=list(ARMS),
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def checked():
    for name, sha in PARENT.items():
        check(digest(Path('../sign-v118') / name) == sha, 'Parent drift: ' + name)
    f, db, data = inputs()
    check(len(np.unique(f['group'])) >= 511, 'Query groups')
    for group in np.unique(f['links'][f['group']]):
        rows = f['links'][f['group']] == group
        check(len(np.unique(f['block'][rows])) == 1, 'Split training cluster')
    return f, db, data


def run(task, f, db, data):
    files, metrics = {}, {}
    start = time.monotonic()
    for j, seed in enumerate(sum(SEEDS, [])):
        bucket, owner = partition(db, seed)
        for k in range(len(BLOCKS)):
            i = j * len(BLOCKS) + k
            split = pools(db, bucket, owner, seed, k)
            d = select(data, f['q'], split, f['block'], 119000 + i)
            path = OUT / f'correction-{i}.npz'
            check(not path.exists(), 'Existing actions')
            np.savez_compressed(path, ix=np.flatnonzero(owner == k), **d)
            files[path.name] = digest(path)
            values = {a: x > 0. for a, x in zip(ARMS, d['pred'])}
            for key in ('active', 'challenge', 'local'):
                values[key] = d[key]
            values['silent'] = d['active'] & (d['observed'] == 0)
            for name, v in values.items():
                value = float(v.mean())
                metrics.setdefault('rate-' + name, []).append(value)
                task.get_logger().report_scalar('rate', name, value, iteration=i)
        print('Sealed', seed, round(time.monotonic() - start, 2))
    return files, metrics


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Existing run')
    f, db, data = checked()
    bind(OUT / 'lock.json', config())
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.19 Residual sign corrections',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    start = time.monotonic()
    try:
        task.connect(config())
        files, metrics = run(task, f, db, data)
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'selection.json', dict(files=files, lock=digest(OUT / 'lock.json'),
                                      trace=trace, seconds=time.monotonic() - start,
                                      metrics=metrics))


if __name__ == '__main__':
    main()
