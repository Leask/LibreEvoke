"""Test transfer of pooled human preferences to disjoint products."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1246_run import LISTS, subset
from l1292_run import checked
from l1293_run import MIX
from l1296_atomscale import lex
from l1300_thindcg import ARMS, FIELDS, PILOT, SEED, evaluate, promote, replay

TEACHER = Path('../farvote-v1251')
INPUTS = {
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    'topcross-v1299': 'ab7520d5b5657f4f15cf4d9302c09779afe3bc60049d1614cd8ac7c991f13da4',
    LISTS.name: '48fb3762447434cb33981a74d7a7e74b89f03ed5d290e4742435eb45fff6eb43',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
}


def config():
    files = ['l1-300-thindcg.md', 'l1300_run.py', 'l1300_thindcg.py', 'test_l1300.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, seed=SEED)


def source(loc, small):
    n = PILOT if small else 2048
    with checked(LISTS, loc) as f:
        rows = subset(f, n)
    with checked(MIX, loc) as f:
        offsets = lex(f['lex'][:len(rows['grade'])], f['scale'])
    check(len(rows['qi']) == n, 'Size')
    with checked(TEACHER, loc) as f:
        reference = f['steps'][:n, :, 0]
    return rows, offsets, reference


def run(small):
    prefix, history, hashes = {}, {}, {}
    for loc in ('es', 'jp'):
        saved = replay(*source(loc, small))
        record = evaluate(saved)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Prefix')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(len(history))] = dict(site=loc, **record)
        print(loc, record['info'], flush=True)
    passed = not small and all(promote(rec) for rec in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.300 Integrated discounts', 'thindcg', ARMS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
