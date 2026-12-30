"""Frozen encoder evaluation only. Read historical FIT, never sealed panels."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l127_router import match
from l1116_masssplit import evaluate
from l1120_crossfit import check_split
from l1153_adapt import cost
from l1153_run import load, source, transform
from l1203_run import INPUTS as PRIOR
from l1212_run import SOURCE, SHA
from l1218_frozenhybrid import judge, student, transitions

OLD = Path('../masscurve-v1203')
TRAIN = Path('../oddpair-v1217')
INPUTS = {
    **PRIOR,
    SOURCE.name: SHA,
    OLD.name: 'ab35d810154753ade7d1567e47cd52af6d699ca9f34ede6b1ccf793472ede1a8',
    TRAIN.name: '3cf9af0f3d9dca8fec2a9964f1edf566904d2f796b82fd6f752fbce1fcdfa66c',
}


def config():
    files = ['l1-218-frozenhybrid.md', 'l1218_frozenhybrid.py', 'l1218_run.py', 'test_l1218.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(inputs=INPUTS, files={f: digest(Path(__file__).with_name(f)) for f in files})


def models(ids, w):
    frozen = json.loads((TRAIN / 'results/fit.json').read_text())['scores']
    hashes = json.loads((SOURCE / 'results/fit.json').read_text())['scores']['hashes']
    out = {}
    for record in frozen['history'].values():
        loc = record['source']
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == hashes[loc], 'Training questions')
        with np.load(path, allow_pickle=False) as f:
            values = student(f['qi'], ids, w, record['learned'])
        out.update({loc + '_' + k: x for k, x in values.items()})
    return out


def run(small):
    db, paired, keys, q, d, _, frozen, scores, z = source()
    ref, previous = load(OLD, 'data', 'fit')
    for k, v in scores.items():
        check(np.array_equal(previous[k], v), 'Baseline')
    scores = {k: previous[k] for k in ref['tables']['dual']['arms']}
    del previous
    check((np.diff(q.indptr) == 64).all(), 'Width')
    qi = q.indices.reshape(-1, 64)
    qw = q.data.astype(float).reshape(-1, 64)
    df = np.bincount(d.indices, minlength=d.shape[1])
    history, cache = {}, dict(keys=keys, qi=qi, qw=qw, block=db['block'], links=db['links'], group=db['group'],
                              dual=db['dual'], ordinary=db['ordinary'], agree=paired['agree'][0])
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        ix = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        base = lex[use] + match(q, doc, keys[use])
        check(np.array_equal(base, scores['live'][use]), 'Base replay')
        steps = models(qi[ix], qw[ix])
        check(np.array_equal(steps['es_strong'], steps['jp_strong']), 'Station drift')
        traffic = ref['history'][label]['learned']['bridge']['traffic']
        for k, move in steps.items():
            if k not in scores:
                scores[k] = np.full(len(keys), np.nan)
                cache['step_' + k] = np.zeros_like(qw, dtype='f')
            cache['step_' + k][ix] = move
            x = q.copy()
            x.data.reshape(-1, 64)[ix] = qw[ix] + move
            check(np.array_equal(x[ix].data.reshape(-1, 64), qw[ix] + move), 'Stored')
            check(cost(q, x, ix, df) == traffic, 'Traffic')
            scores[k][use] = lex[use] + match(x, doc, keys[use])
        table = evaluate(db, paired, scores, use)
        history[label] = dict(traffic=traffic, table=table)
        print(label, traffic['visits'], [table['dual']['arms'][s + '_full'][0][0] for s in ('es', 'jp')], flush=True)
    active = np.isfinite(scores['es_full'])
    check(small or active.all(), 'Coverage')
    links = db['links'][db['group']]
    out = dict(history=history, gate={}, changes={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        out[key] = table = evaluate(db, paired, scores, mask)
        rows = db['dual'][mask[db['dual'][:, 0]]]
        out['changes'][key] = {k: transitions(rows, links, scores['live'], v) for k, v in scores.items()}
        out['gate'][key] = {loc: judge(table, loc) for loc in ('es', 'jp')}
        if not small:
            for task in table:
                for k, v in ref[key][task]['arms'].items():
                    check(table[task]['arms'][k] == v, 'Baseline drift')
    out['passed'] = all(all(v.values()) for scope in out['gate'].values() for v in scope.values())
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == history['1'], 'Pilot')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **scores, **cache)
        out['data'] = digest(path)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
