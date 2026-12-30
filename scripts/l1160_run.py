"""Compare signed atom targets on historical training complements."""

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
from l1159_run import INPUTS as PRIOR
from l1160_concordance import (
    ARMS, DRAWS, SEED, neighbors, permutations, similarity, summary, targets,
)

PARENT = 'attribution-v1158'
INPUTS = {**PRIOR, 'influence-v1159': '890e71556bcfec76e33a23939482dfe0d86fb28a8c1a30c932324a8bd46311d7'}


def config():
    files = ['l1-160-concordance.md', 'l1160_concordance.py', 'l1160_run.py', 'test_l1160.py']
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
        overlap = similarity(q[train])
        order = permutations(a[train], SEED + i)
        signals = targets(utility[train], force[train])
        record = records[label] = dict(n=len(group), groups=len(np.unique(group)),
                                       coverage={}, results={})
        for j, side in enumerate(('outgoing', 'incoming')):
            band = cols[train, j * 8:j * 8 + 8]
            base_map, near, coverage = neighbors(band, group, overlap)
            record['coverage'][side] = coverage
            for key, value in signals.items():
                name = side + '_' + key
                stats, raw = summary(value[:, j], group, order, base_map, near)
                record['results'][name] = stats
                for arm, values in raw.items():
                    saved[label + '_' + name + '_' + arm] = values
        print(label, record['coverage'], flush=True)

    gate = {}
    for name in records['1']['results']:
        results = [v['results'][name] for v in records.values()]
        gate[name] = dict(identity=all(t['identity']['passed'] for t in results),
                          context=all(t['context']['passed'] and t['difference']['passed'] for t in results))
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.160 Training-only atom concordance',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name, t in record['results'].items():
                for key in ARMS:
                    value = t[key]['observed'][1]
                    expected.setdefault(name + '-' + key, []).append(value)
                    task.get_logger().report_scalar(name, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
