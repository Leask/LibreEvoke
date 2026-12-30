"""Fit conditional coactivation without peeking at target slates."""

import json
from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l1203_masscurve import LIMIT, RIDGE, STEPS
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK, FIELDS, SEED
from l1217_run import execute
from l1221_excess import ARMS, compare, experiment

OLD = Path('../oddpair-v1217')
PARENT = '3cf9af0f3d9dca8fec2a9964f1edf566904d2f796b82fd6f752fbce1fcdfa66c'
PREV = Path('../pairnoise-v1220')
NOISE = '897f8b9f154cd67db7baf624bc0c81323a821b5810762b78e473895ff9df4c0c'


def config():
    files = ['l1-221-excess.md', 'l1221_excess.py', 'l1221_run.py', 'test_l1221.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, PREV.name: NOISE}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, seed=SEED, steps=STEPS, limit=LIMIT,
                ridge=RIDGE, mass=.025, fields=list(FIELDS))


def replay(loc, info, saved, small):
    fit = json.loads((OLD / 'results/fit.json').read_text())
    if small:
        path = OLD / 'results/smoke.json'
        check(digest(path) == fit['smoke'], 'Prior pilot')
        ref = json.loads(path.read_text())['scores']
    else:
        ref = fit['scores']
        path = OLD / 'data' / (loc + '.npz')
        check(digest(path) == ref['hashes'][loc], 'Action reference')
        with np.load(path, allow_pickle=False) as data:
            check(np.array_equal(data['margin_base'], saved['margin_base']), 'Base margins')
            check(np.array_equal(data['label_flipped'], saved['label_flipped']), 'Signs')
            check(np.array_equal(data['design_full'][:, :, :3], saved['design_full'][:, :, :3]), 'Design')
            for k in ('full', 'shifted', 'flipped'):
                check(np.array_equal(abs(data['step_full']).sum(1), abs(saved['step_' + k]).sum(1)), 'Cost')
    label = '0' if loc == 'es' else '1'
    compare(info, ref['history'][label])


if __name__ == '__main__':
    execute(config(), experiment, replay, 'L1.221 Conditional coactivation', 'excess', ARMS)
