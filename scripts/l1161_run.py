"""Predict finite utility from other training groups' margins."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l127_router import match
from l1120_crossfit import check_split
from l1147_cone import tasks
from l1153_run import load, source, transform
from l1155_finiteband import compare, hypothetical, labels
from l1159_influence import group_ids
from l1160_concordance import neighbors, targets
from l1160_run import INPUTS as PRIOR
from l1161_signedsource import ARMS, DRAWS, SEED, concordance, margins, role, sides

PARENT = 'attribution-v1158'
INPUTS = {**PRIOR, 'concordance-v1160': 'f50485c83f4ede09ceab06a0f71252a3b94eb285c487ea27789b99da97bc7f7a'}


def config():
    files = ['l1-161-signedsource.md', 'l1161_signedsource.py', 'l1161_run.py', 'test_l1161.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, draws=DRAWS)


def run(small):
    db, paired, keys, q, d, _, frozen, refs, z = source()
    _, archive = load(Path('..') / PARENT, 'data', 'fit')
    a, cols = archive['values'], archive['cols']
    original, _ = load(Path('../finiteband-v1155'), 'data', 'fit')
    links = group_ids(keys, db['links'][db['group']], len(a))
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, lex = transform(d, z, frozen, label)
        semantic = match(q, mat, keys)
        base = lex + semantic
        check(np.array_equal(base[take], refs['live'][take]), 'Score replay')
        terms = tasks(db, paired, ~take)
        target = np.unique(keys[take, 0])
        train = ~np.isin(np.arange(len(a)), target)
        changed = np.full((len(base), 64), np.nan, order='F')
        changed[~take] = hypothetical(keys, mat, cols, a, semantic, lex, ~take)
        utility = labels(keys[:, 0], base, changed, terms, q.shape[0])
        check(not utility[target].any() and not utility[a[:, 0] == 0.].any(), 'Target')
        force, before = compare(a, utility)
        ref = original['history'][label]['stats']
        check(before == ref['before'] and int((utility > 0.).sum()) == ref['positive']
              and int((utility < 0.).sum()) == ref['negative'], 'Finite targets')
        group = links[train]
        values, info = margins(keys[:, 0], base, changed, sides(terms), len(a))
        check(not values[:, :, target].any(), 'Held')
        truth = targets(utility[train], force[train])['utility']
        record = records[label] = dict(n=len(group), groups=len(np.unique(group)),
                                       coverage={}, results={}, evidence=info)
        overlap = np.zeros((len(group), len(group)), dtype=np.uint8)
        for j, side in enumerate(('outgoing', 'incoming')):
            band = cols[train, j * 8:j * 8 + 8]
            graph, _, coverage = neighbors(band, group, overlap)
            record['coverage'][side] = coverage
            for k, pop in enumerate(('all', 'far')):
                signal = role(values[k][:, train], j)
                name = side + '_' + pop
                stats, direct, null = concordance(signal, truth[:, j], group, graph, SEED + i)
                record['results'][name] = stats
                saved[label + '_' + name + '_direct'] = direct
                saved[label + '_' + name + '_null'] = null
        print(label, info, flush=True)
    gate = {n: all(h['results'][n]['passed'] for h in records.values()) for n in record['results']}
    out = dict(history=records, gate=gate)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.161 Signed sources',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name, t in record['results'].items():
                for key in ARMS:
                    value = t[key][1]
                    expected.setdefault(name + '-' + key, []).append(value)
                    task.get_logger().report_scalar(name, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
