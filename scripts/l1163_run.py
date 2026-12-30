"""Local and global orientation in historical training complements."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import source, transform
from l1159_influence import group_ids
from l1162_run import INPUTS as PRIOR
from l1162_pairkernel import DRAWS, FIELDS, SEED, rectangles
from l164_run import panel
from l1163_crossspace import ARMS, PARENT, cached, dense_directions, sparse_directions, study

PREVIOUS = 'pairkernel-v1162'
INPUTS = {**PRIOR, PREVIOUS: '33b1467155fdd532032285170e889f2491bf0da84c0a0511684030e8194bae29'}


def config():
    files = ['l1-163-crossspace.md', 'l1163_crossspace.py', 'l1163_run.py', 'test_l1163.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                dense=PARENT, inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, draws=DRAWS)


def run(small):
    db, _, keys, q, d, _, frozen, _, z = source()
    path = Path('..') / PREVIOUS / 'results/fit.json'
    previous = json.loads(path.read_text())['scores']['history']
    tables = cached(db, panel(db)[0], keys)
    links = group_ids(keys, db['links'][db['group']], q.shape[0])
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        mat, _ = transform(d, z, frozen, label)
        rows = db['dual'][~take[db['dual'][:, 0]]]
        check(not take[rows].any(), 'Held key')
        pairs, groups, delta, n = rectangles(keys, rows, links, mat)
        check(len(rows) == n, 'Already unique')
        sparse = sparse_directions(q, pairs, delta)
        dense = dense_directions(keys, rows, pairs, tables)
        results, archive = study(sparse, dense, groups, i)
        old = previous[label]['results']['contrast']
        check(all(abs(old[f] - results['SS'][f]) < 1.e-10 for f in FIELDS), 'SS replay')
        count = np.unique(groups, return_counts=True)[1]
        records[label] = dict(rows=n, pairs=len(pairs), groups=len(count), results=results)
        for name, array in archive.items():
            saved[label + '_' + name] = array
        print(label, len(pairs), len(count), flush=True)
    gate = {n: all(h['results'][n]['passed'] for h in records.values()) for n in results}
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.163 Cross-space orientation',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name, t in record['results'].items():
                for key in FIELDS:
                    value = t[key]
                    expected.setdefault(name + '-' + key, []).append(value)
                    task.get_logger().report_scalar(name, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
