"""Check a necessary feasibility condition without fitting any score."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import prepare
from l164_run import panel
from l1116_masssplit import evaluate
from l1144_run import INPUTS as PRIOR
from l1145_feasible import diagnose

BASE = Path('../fixedmix-v1144')
INPUTS = {
    'witnessgap-v1143': PRIOR['witnessgap-v1143'],
    'fixedmix-v1144': 'f6b3b713a074eadd260298d31272809daaf4bd536ebae9c840ae587376d98505',
}


def config():
    files = ['l1-145-feasible.md', 'l1145_feasible.py', 'l1145_run.py', 'test_l1145.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, inputs=INPUTS)


def analyze(db, paired, weights, saved, scores, pilot):
    active = db['block'] == 1 if pilot else db['block'] >= 0
    for k, mask in [('all', active), ('outside', active & (db['block'] != 0))]:
        target = saved['history']['1'] if pilot else saved['overall'][k]
        for task, value in evaluate(db, paired, scores, mask).items():
            check(value['arms'] == target[task]['arms'], 'Baseline drift')
    raw = db['dual'], paired['agree'][0]
    left, right = [r[active[r[:, 0]]] for r in raw]
    rows = np.vstack([left, right])
    dual = np.arange(len(rows)) < len(left)
    check((db['block'][rows] == db['block'][rows[:, :1]]).all(), 'Mixed folds')
    fold = db['block'][rows[:, 0]]
    ratios = {}
    for name in ('a_to_b', 'b_to_a'):
        lut = {}
        for key, entry in weights.items():
            s, t = entry[name]['weights']
            lut[int(key)] = Fraction(t) / Fraction(s)
        ratios[name[0]] = [lut[i] for i in fold]
    result = diagnose(rows, db['group'][rows[:, 0]], db['links'], fold, dual, scores, ratios)
    return dict(dual=len(left), agree=len(right), paths=result)


def run(small):
    weights = json.loads(Path('../witnessgap-v1143/results/fit.json').read_text())
    old = json.loads((BASE / 'results/fit.json').read_text())['scores']
    file = BASE / 'data/fit.npz'
    check(digest(file) == old['data'], 'Score drift')
    with np.load(file, allow_pickle=False) as z:
        data = dict(z)
    db = prepare()
    _, paired, _ = panel(db)
    args = db, paired, weights['scores']['history'], old, data
    out = {'1': analyze(*args, True)}
    if not small:
        check(out['1'] == receipt('smoke')['scores']['history']['1'], 'Fold replay')
        out['all'] = analyze(*args, False)
    passed = {k: v['strong']['feasible'] > 0 for k, v in list(out.values())[-1]['paths'].items()}
    return dict(history=out, passed=passed)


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
    print(mode, scores['passed'])


if __name__ == '__main__':
    main()
