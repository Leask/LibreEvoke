"""Replay actual held-out scores; do not fit alpha."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l164_run import panel
from l1116_masssplit import evaluate
from l1147_cone import risk, tasks
from l1148_chord import diagnose, summary

BASE = Path('../cone-v1147')
INPUTS = {'cone-v1147': '44eb7fb617d29c3fbfa973017e94a36487aed7d2b8f4a0e9de3cd9105ff8595c'}
TASKS = ('ordinary', 'dual', 'agree')
ARMS = ('cone', 'mean', 'shuffle', 'reverse')


def config():
    files = ['l1-148-chord.md', 'l1148_chord.py', 'l1148_run.py', 'test_l1148.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=INPUTS)


def replay(db, paired, saved, scores, fold):
    mask = db['block'] == fold
    scale = saved['scale']
    terms = tasks(db, paired, mask)
    table = evaluate(db, paired, scores, mask)
    check(scale > 0. and table == saved['tables'], 'Replay')
    baseline = scores['soft']
    initial = risk(baseline, terms, scale, False)[0]
    odd = .5 * (scores['cone'] - scores['reverse'])
    result = {}
    for arm in ARMS:
        record = {}
        endpoint = scores[arm]
        final = risk(endpoint, terms, scale, False)[0]
        ref = np.array(saved['motions'][arm]['held'])
        check(np.max(abs(final - initial - ref)) < 1.e-10, 'Risk replay')
        for j, (name, (i, k, wt)) in enumerate(zip(TASKS, terms)):
            link = db['links'][db['group'][i[:, 0]]]
            z = (baseline[i] - baseline[k]) / scale
            end = (endpoint[i] - endpoint[k]) / scale
            sym = None
            if arm in ('cone', 'reverse'):
                sign = 1 if arm == 'cone' else -1
                sym = z + sign * (odd[i] - odd[k]) / scale
            info = diagnose(z, end, sym, wt, link)
            guard(info, table[name], arm)
            delta = np.asarray(info['mean'])[:, 3]
            check(np.max(abs(delta - ref[2 * j:2 * j + 2])) < 1.e-10, 'Decomposition')
            record[name] = info
        result[arm] = record
    return result


def guard(info, ranks, arm):
    out = ranks['arms'][arm][0]
    base = ranks['arms']['soft'][0]
    check(info['links'] == ranks['links'] and info['n'] == ranks['n'], 'Counts')
    check(out[0] - base[0] == info['gain'] - info['drop'], 'Flips')
    check(abs(out[2] - base[2] - info['mean'][1][5]) < 1.e-10, 'Linked flips')


def run(small):
    old = json.loads((BASE / 'results/fit.json').read_text())['scores']
    file = BASE / 'data/fit.npz'
    check(digest(file) == old['data'], 'Score drift')
    with np.load(file, allow_pickle=False) as z:
        scores = dict(z)
    db = prepare()
    _, paired, _ = panel(db)
    folds = {}
    for i in ([1] if small else range(5)):
        folds[str(i)] = replay(db, paired, old['history'][str(i)], scores, i)
    combined = {}
    if not small:
        for scope, expected in [('all', old['tables']), ('outside', old['outside'])]:
            rows = [v for i, v in folds.items() if scope == 'all' or i != '0']
            combined[scope] = {}
            for arm in ARMS:
                record = {}
                for task in TASKS:
                    info = summary([r[arm][task] for r in rows])
                    guard(info, expected[task], arm)
                    record[task] = info
                combined[scope][arm] = record
    return dict(history=folds, pooled=combined, data=old['data'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    scores = run(mode == 'smoke')
    if mode == 'fit':
        check(scores['history']['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
    bind(dest, dict(config=setup, scores=scores))
    print(mode, scores['history']['1']['cone']['agree']['mean'][1])


if __name__ == '__main__':
    main()
