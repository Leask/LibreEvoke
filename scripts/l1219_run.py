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
from l1218_run import INPUTS as PRIOR, SOURCE, TRAIN
from l1219_factorbank import CELLS, breakdown, contrasts, cross, verdict

OLD = Path('../frozenhybrid-v1218')
INPUTS = {**PRIOR, OLD.name: '34cb23e4a0de2be0e575f66cdc5bcb73afaa03f6ea3a6ff0b9a388a58334e036'}


def config():
    files = ['l1-219-factorbank.md', 'l1219_factorbank.py', 'l1219_run.py', 'test_l1219.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(inputs=INPUTS, files={f: digest(Path(__file__).with_name(f)) for f in files})


def models(ids, w):
    frozen = json.loads((TRAIN / 'results/fit.json').read_text())['scores']
    hashes = json.loads((SOURCE / 'results/fit.json').read_text())['scores']['hashes']
    banks, beta = {}, {}
    for record in frozen['history'].values():
        loc = record['source']
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == hashes[loc], 'Training questions')
        with np.load(path, allow_pickle=False) as f:
            banks[loc[0]] = f['qi']
        beta[loc[0]] = np.array(record['learned']['full']['beta'])
    return cross(banks, beta, ids, w)


def run(small):
    db, paired, keys, q, d, _, frozen, prior, z = source()
    ref, prev = load(OLD, 'data', 'fit')
    qi = q.indices.reshape(-1, 64)
    qw = q.data.astype(float).reshape(-1, 64)
    for k, v in dict(keys=keys, qi=qi, qw=qw, live=prior['live']).items():
        check(np.array_equal(prev[k], v), 'Source drift')
    scores = {k: np.full(len(keys), np.nan) for k in CELLS}
    scores['live'] = prev['live']
    cache = {'step_' + k: np.zeros_like(qw, dtype='f') for k in CELLS}
    df = np.bincount(d.indices, minlength=d.shape[1])
    history = {}
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        ix = np.unique(keys[use, 0])
        doc, lex = transform(d, z, frozen, label)
        base = lex[use] + match(q, doc, keys[use])
        check(np.array_equal(base, scores['live'][use]), 'Base replay')
        steps = models(qi[ix], qw[ix])
        traffic = ref['history'][label]['traffic']
        for k, move in steps.items():
            cache['step_' + k][ix] = move
            x = q.copy()
            x.data.reshape(-1, 64)[ix] = qw[ix] + move
            check(np.array_equal(x[ix].data.reshape(-1, 64), qw[ix] + move), 'Stored')
            check(cost(q, x, ix, df) == traffic, 'Traffic')
            scores[k][use] = lex[use] + match(x, doc, keys[use])
        for k, old in [('ee', 'es_full'), ('jj', 'jp_full')]:
            check(np.array_equal(steps[k], prev['step_' + old][ix]), 'Diagonal transfer')
            check(np.array_equal(scores[k][use], prev[old][use]), 'Diagonal score')
        table = evaluate(db, paired, scores, use)
        history[label] = dict(traffic=traffic, table=table)
        print(label, [table['dual']['arms'][k][0][0] for k in CELLS], flush=True)
    active = np.isfinite(scores['ee'])
    check(small or active.all(), 'Coverage')
    out = dict(history=history, edges={}, effects={})
    for key, mask in [('tables', active), ('outside', active & (db['block'] != 0))]:
        out[key] = table = evaluate(db, paired, scores, mask)
        rows = db['dual'][mask[db['dual'][:, 0]]]
        links = db['links'][db['group'][rows[:, 0]]]
        ix = np.unique(keys[mask, 0])
        moves = {k: cache['step_' + k][ix] for k in CELLS}
        out['edges'][key] = contrasts(rows, links, scores, moves)
        out['effects'][key] = {k: breakdown(v['arms']) for k, v in table.items()}
    out['sensitivity'] = verdict(out['edges'])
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
