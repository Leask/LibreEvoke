"""Lock both disjoint product-family acquisition schedules before B replay."""

from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l117_steps import BLOCKS, partition, pools
from l120_run import inputs as load
from l121_depth import DEPTHS, acquire, policy

SEEDS = [list(range(start, start + 8)) for start in (12100, 12120)]
PARENT = {
    'report.json': '5980e94cfe05228ec67676f8f68d5dde164d6ae7bc4dc0f609ec3ed724d74331',
    'transfer.json': '4fd6cb3b985c31d4f7a40abb4e06250ddf337864bdc83e4f10197dd7c7fe2ca5',
    'acquisition.json': 'ad5753c592ac6e9f17941f9a6b0b839d3ffde79313ee88729e5a5625b641babe',
    'unique.json': '0343b4944f5f8ba24cda723bc21993d6d81e90bfc4488135cd8711d441ac5d41',
}


def config():
    files = ['l1-21-depth.md', 'l121_depth.py', 'l121_run.py']
    return dict(parent=PARENT, source='9c5c5c0c87a77026dbad20a291a0323d686fefe9',
                seeds=SEEDS, depths=list(DEPTHS),
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def inputs():
    for name, sha in PARENT.items():
        check(digest(Path('../margin-v120/results') / name) == sha, 'Parent drift: ' + name)
    return load()


def run(task, f, db, data):
    files, metrics = {}, {}
    start = time.monotonic()
    for j, seed in enumerate(sum(SEEDS, [])):
        bucket, owner = partition(db, seed)
        for k in range(len(BLOCKS)):
            i = j * len(BLOCKS) + k
            split = pools(db, bucket, owner, seed, k)
            d = acquire(f, db, data, split, 121000 + i)
            choices = policy(d)
            path = OUT / f'depth-{i}.npz'
            check(not path.exists(), 'Existing selection')
            np.savez_compressed(path, ix=np.flatnonzero(owner == k), **d)
            files[path.name] = digest(path)
            values = dict(quiet=d['quiet'].sum(), slots=d['price'], displaced=d['displaced'].sum())
            for n in DEPTHS:
                values[f'available{n}'] = (d['depth'] >= n).sum()
                values[f'changed{n}'] = choices[f'all{n}'].sum()
            for name, v in values.items():
                value = float(v)
                metrics.setdefault('count-' + name, []).append(value)
                task.get_logger().report_scalar('count', name, value, iteration=i)
        print('Sealed', seed, round(time.monotonic() - start, 2))
    return files, metrics


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Existing run')
    f, db, data = inputs()
    bind(OUT / 'lock.json', config())
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.21 Disjoint product-family supervision',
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
