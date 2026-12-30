"""Single-bit collision routing from training-only cross moments."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l110_fresh import fingerprint
from l112_data import inputs
from l123_run import compare, margins
from l126_witness import chunks
from l127_capacity import common, load
from l127_router import MIN_GROUPS, SEED, WIDTH, alignment, encode, learn, match
from l127_router import orientation, sketch, subset

PARENT = 'ca1cf130caa88c0b789e29e22b467740542c624ee41865279fe728fc3b3a9fd0'
CAP = '1ce005a0998dd943a2d5ec32e7d30406cee4e91a10998f915367232dc293f407'


def config():
    names = ['l1-27-split.md', 'l127_router.py', 'l127_run.py', 'test_l127_router.py']
    check(digest(OUT / 'capacity.json') == CAP, 'Capacity drift')
    check(receipt('capacity')['files']['l127_capacity.py']
          == digest(Path(__file__).with_name('l127_capacity.py')), 'Probe changed')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in names},
                seed=SEED, width=WIDTH, groups=MIN_GROUPS, parent=PARENT, cap=CAP)


def witness(db, pairs):
    with chdir('../witness-v126'):
        check(digest(OUT / 'fit.json') == PARENT, 'Witness drift')
        fit = receipt('fit')
        check(fit['lock'] == digest(OUT / 'lock.json'), 'Lock')
        check(receipt('lock')['keys'] == fingerprint(pairs.tolist()), 'Different FIT keys')
        values = np.full(len(pairs), np.nan)
        first, second = chunks(db['block'])
        for j, idx in enumerate(first + second):
            name = f'score-{j:03d}'
            path = DATA / (name + '.npy')
            check(digest(OUT / (name + '.json')) == fit['files'][name], 'Seal')
            rec = receipt(name)
            check(rec['sha'] == digest(path) and rec['ids'] == fingerprint(idx.tolist()), 'Shard')
            values[idx] = np.load(path, allow_pickle=False)
    check(np.isfinite(values).all(), 'Missing FIT scores')
    return values


def fit_block(k, x, y, edge, group, train, hits, teach):
    ix = subset(hits, train)
    rules = learn(x, y, edge[train], group[train], ix, orientation(teach[train]), SEED + k)
    stats = {}
    for name, bank in rules.items():
        stats[name] = dict(n=len(bank), train=alignment(x, y, edge[train], ix, bank),
                           held=alignment(x, y, edge[~train], subset(hits, ~train), bank))
    return rules, stats


def rescore(q, d, x, y, pairs, rules, baseline):
    qi, subq = np.unique(pairs[:, 0], return_inverse=True)
    di, subd = np.unique(pairs[:, 1], return_inverse=True)
    keys = np.column_stack([subq, subd])
    left, right = q[qi], d[di]
    check(np.array_equal(match(left, right, keys), baseline), 'Original dot mismatch')
    score = {}
    for name, bank in rules.items():
        a, _ = encode(left, x[qi], bank, True)
        b, _ = encode(right, y[di], bank, False)
        v = match(a, b, keys)
        check((v <= baseline + 1.e-12).all(), 'Unexpected new collision')
        score[name] = v
    return score


def run(small):
    db, q, d, edge, pairs, group, block = load()
    f = db['block']
    use = [1] if small else list(range(5))
    hits, _ = common(q, d, edge)
    teach = margins(witness(db, pairs), db['dual'])
    with chdir('../consensus-v113'):
        basis = np.asarray(inputs()[4])
    x, y = sketch(q, d, basis)
    scores = dict(frozen=db['sem'] + db['bm'])
    params = {}
    for k in use:
        bank, stats = fit_block(k, x, y, edge, group, block != k, hits, teach)
        params[str(k)] = stats
        pick = f == k
        pred = rescore(q, d, x, y, pairs[pick], bank, db['sem'][pick])
        for name, values in pred.items():
            scores.setdefault(name, np.full(len(pairs), np.nan))[pick] = values + db['bm'][pick]
        print(k, stats['learned'])
    check(all(np.isfinite(v[np.isin(f, use)]).all() for v in scores.values()), 'Missing score')
    report = {}
    for key in ('dual', 'ordinary'):
        index = db[key]
        index = index[np.isin(f[index[:, 0]], use)]
        groups = db['group'][index[:, 0]]
        report[key] = compare({k: margins(v, index) for k, v in scores.items()}, groups,
                              db['links'], key == 'dual')
        arms = report[key]['arms']
        print(key, len(groups), {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
        if not small:
            check(arms['frozen']['wins'] == (3040 if key == 'dual' else 320852), 'Baseline mismatch')
    return dict(report, params=params)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.27 Contextual split',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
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
