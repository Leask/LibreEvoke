"""Measure within-cell selection with frozen predictions."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import data
from l156_response import hits
from l168_run import states
from l172_diagonal import SPEC, dictionary
from l189_exclusive import SEED, covariates, geometry, targets
from l189_run import catalog, metrics
from l191_odds import ARMS
from l192_within import decompose, replay

PARENT = '8bd3ad66a1f1d79d494eee763e509f2cca62224379dc19ee94b18d269287a333'
CONTROL = '512c001fa945cf725c0c67cb8ebb94e52037269b520391c3c55c08b384cd0ffa'


def config():
    files = ['l1-92-within.md', 'l192_within.py', 'l192_run.py', 'test_l192.py']
    check(digest(Path('../odds-v191/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../exclusive-v189/results/fit.json')) == CONTROL, 'Exposure')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, control=CONTROL, model=SPEC['sha256'], seed=SEED)


def run(small):
    with chdir('../exclusive-v189'):
        ref = receipt('smoke' if small else 'fit')['scores']
    with chdir('../odds-v191'):
        parent = receipt('smoke' if small else 'fit')['scores']
    idle()
    db = prepare()
    rect = catalog(db)
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    hit = hits(q, d, keys)
    used, count, y = targets(rect, hit[0], hit[1], len(keys))
    row, atom, left, right = [v[used] for v in hit]
    group = db['group'][row]
    mass = left.astype(float) * right * count
    blocks = db['block'][row]
    sides = ('query', 'document')
    extra = {}
    head = dictionary()[0]
    idle()
    torch.use_deterministic_algorithms(True)
    head = torch.nn.functional.normalize(head.cuda())
    perm = np.random.default_rng(SEED + 2).permutation(len(head))
    rotated = head[torch.as_tensor(perm, device='cuda')]
    for i, side in enumerate(sides):
        mat, names = (q, ids) if i == 0 else (d, np.unique(db['ids']))
        context = states(mat, names, side)
        extra[side] = geometry(mat, keys[row, i], atom, context, head, SEED + i)
        shared = geometry(mat, keys[row, i], atom, context, rotated, SEED + i)
        extra[side]['shared'] = shared['learned']
        del context, shared
    output = {k: np.full(len(y), np.nan) for k in ARMS}
    for fold in ([1] if small else np.unique(blocks)):
        held = blocks == fold
        support = db['block'] != fold
        old = ref['history'][str(fold)]
        xs = []
        for i, side in enumerate(sides):
            mat, val = (q, left) if i == 0 else (d, right)
            ids = np.unique(keys[support, i])
            check(not np.intersect1d(ids, keys[~support, i]).size, 'Text leak')
            x = covariates(mat, ids, keys[row, i], atom, val)
            xs.append({a: np.column_stack([x[held], z[held]]) for a, z in extra[side].items()})
        prior = [old[side]['learned'] for side in sides]
        frozen = parent['history'][str(fold)]
        values = replay(xs, prior, frozen['heads'])
        part = metrics(y[held, 2], values, mass[held], group[held])
        for arm in ARMS:
            output[arm][held] = values[arm]
            for key, v in part[arm].items():
                check(np.allclose(v, frozen['held'][arm][key], rtol=0., atol=1.e-8), 'Held replay')
    keep = blocks == 1 if small else np.ones(len(y), bool)
    check(count[keep].sum() == ref['count'] and keep.sum() == ref['n'], 'Exposures')
    scopes = dict(all=keep)
    if not small:
        scopes['outside'] = blocks != 0
        scopes.update({str(t): blocks == t for t in np.unique(blocks)})
    tables = {}
    for tag, mask in scopes.items():
        preds = {a: v[mask] for a, v in output.items()}
        table = decompose(row[mask], group[mask], mass[mask], y[mask, 2], preds)
        tables[tag] = table
        print(tag, table['arms']['learned']['pooled'])
    return dict(tables=tables, count=ref['count'], n=ref['n'],
                peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
