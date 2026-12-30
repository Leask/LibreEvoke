"""Census on the fixed L1.22 development role, with pilot replay."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l122_features import labels, load, units, views
from l1191_run import order_hash
from l1193_devweak import FIELDS, choose, observe

SOURCE = Path('../transfer-v122')
INPUTS = {
    'weaksource-v1192': '2531854181aef75112ce9193cf3b3e7e39f7498f3151498a5a06f5f0cf1ea06d',
    'transfer-v122': '8a73b6d15a7953eca30c0abaee5510998d0a9a18fcc1adc03fbab58ce84553eb',
}
PANELS = {
    'catalog': '745540fe5fe6e7d61858df668ed5b6b4ae664c1b30f702fadf9f266c44a082eb',
    'pilot': 'ecb4995cb609cf72666a746324d4aeaf3d871d709a43d1e57e0763dcba5f1520',
}


def config():
    files = ['l1-193-devweak.md', 'l1193_devweak.py', 'l1193_run.py', 'test_l1193.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    for name, h in PANELS.items():
        check(digest(SOURCE / 'results' / (name + '.json')) == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, panels=PANELS, model=SPEC['sha256'], fields=list(FIELDS))


def remaining(pilot, seen):
    dev = units('dev')
    q, _, _ = views(dev)
    check(len(dev) == 1908 and len(q) == 3816, 'DEV size')
    mask = np.isin(q[::2], [u['q'][0] for u in pilot])
    check([u for u, keep in zip(dev, mask) if keep] == pilot, 'Pilot identities')
    grade = labels('dev', 'b')
    pick = np.repeat(mask, 2)
    check(np.array_equal(grade[pick], seen), 'Pilot labels')
    return [u for u, keep in zip(dev, mask) if not keep], grade[~pick]


def run(small):
    records, saved = {}, {}
    with chdir(SOURCE):
        pilot = units('pilot')
        check(len(pilot) == 128 and receipt('pilot')['model'] == SPEC['sha256'], 'Pilot size/model')
        seen = labels('pilot', 'b')
        data = load('pilot')
        check(np.array_equal(seen >= 0, data['valid'][:, :8]), 'Pilot alignment')
        scores = np.einsum('ij,ikj->ik', data['q'], data['x'][:, :8], dtype=float)
        grades = [seen] if small else [seen, remaining(pilot, seen)[1]]
    for i, grade in enumerate(grades):
        stats, roster = choose(grade)
        stats['order'] = order_hash(roster)
        if not i:
            stats['votes'] = observe(scores, roster)
        records[str(i)] = stats
        saved[str(i)] = np.array([stats[k] for k in FIELDS])
        print(i, stats, flush=True)
    out = dict(history=records)
    if not small:
        check(receipt('smoke')['scores']['history']['0'] == records['0'], 'Pilot drift')
        a, b = records.values()
        for key, count in [('pairs', 12242), ('opposed', 50), ('blocked', 32)]:
            check(a[key] + b[key] == count, key)
        out['gate'] = a['selected'] >= 10 and b['selected'] >= 256
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **saved)
        out['data'] = digest(path)
    return out


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.193 DEV dyad census',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('devweak-' + key, []).append(value)
                task.get_logger().report_scalar('devweak', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
