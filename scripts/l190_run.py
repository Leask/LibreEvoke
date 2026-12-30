"""Replay and separate the errors in a product of support probabilities."""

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
from l189_exclusive import ARMS, SEED, covariates, geometry, targets
from l189_run import catalog, metrics
from l190_dependence import audit, predict

PARENT = '512c001fa945cf725c0c67cb8ebb94e52037269b520391c3c55c08b384cd0ffa'
CONTROL = 'c75c18b67dec395e17cc320bac33de55867be1d1b3aa92071cae8b966dfc49d6'


def config():
    files = ['l1-90-dependence.md', 'l190_dependence.py', 'l190_run.py', 'test_l190.py']
    check(digest(Path('../exclusive-v189/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../conditional-v183/results/fit.json')) == CONTROL, 'Exposure')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, control=CONTROL, model=SPEC['sha256'], seed=SEED)


def run(small):
    with chdir('../exclusive-v189'):
        ref = receipt('smoke' if small else 'fit')['scores']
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
    for i, side in enumerate(sides):
        mat, names = (q, ids) if i == 0 else (d, np.unique(db['ids']))
        context = states(mat, names, side)
        extra[side] = geometry(mat, keys[row, i], atom, context, head, SEED + i)
        del context
    output = {side: {a: np.full(len(y), np.nan) for a in ARMS} for side in (*sides, 'joint')}
    for fold in ([1] if small else np.unique(blocks)):
        held = blocks == fold
        support = db['block'] != fold
        hp = ref['history'][str(fold)]
        for i, side in enumerate(sides):
            mat, val = (q, left) if i == 0 else (d, right)
            train_ids = np.unique(keys[support, i])
            check(not np.intersect1d(train_ids, keys[~support, i]).size, 'Text leak')
            x = covariates(mat, train_ids, keys[row, i], atom, val)
            for arm in ARMS:
                design = x
                if arm in extra[side]:
                    design = np.column_stack((x, extra[side][arm]))
                pred = predict(design, hp[side][arm])
                output[side][arm][held] = pred[held]
        for a in ARMS:
            output['joint'][a][held] = output['query'][a][held] * output['document'][a][held]
    keep = blocks == 1 if small else np.ones(len(y), bool)
    report = {name: metrics(y[keep, i], {a: v[keep] for a, v in by.items()},
                            mass[keep], group[keep]) for i, (name, by) in enumerate(output.items())}
    check(count[keep].sum() == ref['count'] and keep.sum() == ref['n'], 'Exposures')
    for side, arms in report.items():
        for arm, result in arms.items():
            for name, value in result.items():
                stored = ref['metrics'][side][arm][name]
                check(np.allclose(value, stored, rtol=0., atol=1.e-8), 'Head replay')
    scopes = dict(all=keep)
    if not small:
        scopes['outside'] = blocks != 0
        scopes.update({str(t): blocks == t for t in np.unique(blocks)})
    tables = {}
    for tag, mask in scopes.items():
        heads = [{k: v[mask] for k, v in output[s].items()} for s in sides]
        tables[tag] = audit(y[mask], mass[mask], group[mask], heads)
        print(tag, tables[tag]['error']['pooled'])
    return dict(metrics=report, tables=tables, count=ref['count'], n=ref['n'])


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
