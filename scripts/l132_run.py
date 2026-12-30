"""Test the value of selecting a single hard negative from a private pool."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l122_contrast import intervene
from l123_run import compare, margins, prepare, universe
from l127_run import witness
from l132_anchor import SEED, directions, project, roles

PARENT = 'ca1cf130caa88c0b789e29e22b467740542c624ee41865279fe728fc3b3a9fd0'


def config():
    files = ['l1-32-anchor.md', 'l132_anchor.py', 'l132_run.py', 'test_l132.py']
    check(digest(Path('../witness-v126/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        _, f, raw, docs, _ = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Misalignment')
    ids = np.searchsorted(f['ids'], pairs[:, 0])
    check(np.array_equal(f['ids'][ids], pairs[:, 0]), 'Misaligned queries')
    q = f['strength'].astype(float)
    slot = f['atoms'][ids]
    x = project(docs, pairs[:, 1], slot)
    check(x.shape == slot.shape, 'Feature axes')
    check(np.allclose((x * q[ids]).sum(1), db['sem'], rtol=1.e-10, atol=1.e-12),
          'Projection drift')
    dual, regular = db['dual'], db['ordinary']
    support, keep = roles(raw['family'][pairs[:, 1]], dual, regular)
    wanted = db['block'] == 1 if small else np.ones(len(pairs), bool)
    support &= wanted[regular[:, 0]]
    keep &= wanted[regular[:, 0]]
    base = db['sem'] + db['bm']
    direction, used, stats = directions(regular[support], witness(db, pairs), base, ids, x, len(q))
    stats.update(support=int(support.sum()), ordinary=int(keep.sum()))
    print(stats)
    scores = dict(frozen=base)
    for name, value in direction.items():
        revised = intervene(q, value)
        revised[~used] = q[~used]
        scores[name] = (x * revised[ids]).sum(1) + db['bm']

    selected = dual[wanted[dual[:, 0]]]
    active = used[ids[selected[:, ::2]]].sum(1)
    stats['exposure'] = np.bincount(active, minlength=3).tolist()
    report = {}
    for key, ix in [('dual', selected), ('exposed', selected[active > 0]),
                    ('ordinary', regular[keep])]:
        g = db['group'][ix[:, 0]]
        report[key] = compare({k: margins(v, ix) for k, v in scores.items()}, g, db['links'],
                              key != 'ordinary')
        arms = report[key]['arms']
        print(key, len(ix), {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
    if not small:
        check(report['dual']['arms']['frozen']['wins'] == 3040, 'Baseline drift')
    return dict(report, stats=stats)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.32 Private negative selection',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'exposed'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
