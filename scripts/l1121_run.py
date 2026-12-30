"""Compare the same held products across exclusive upstream models."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l127_router import match
from l156_response import hits
from l160_common import design, roles
from l168_gate import encode, gate
from l168_run import CONTROL
from l169_run import PARENT as DOC
from l170_slack import adjust
from l1116_run import source
from l1120_crossfit import check_split
from l1121_drift import combine, comparisons, measure, migration, switches

PARENT = '2f7db3a7332f418fc628081e61662822c29c5fb6eab783eb228c0a7b4b12d1d6'
PRIOR = 'd0949ac268e57648d212204701365808f3ccb025dd134caee9dbf8d491272bbf'


def config():
    files = ['l1-121-drift.md', 'l1121_drift.py', 'l1121_run.py', 'test_l1121.py']
    check(digest(Path('../crossfit-v1120/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../slack-v170/results/fit.json')) == PRIOR, 'Prior')
    check(digest(Path('../gate-v168/results/fit.json')) == DOC, 'Context')
    check(digest(Path('../neighbors-v166b/results/fit.json')) == CONTROL, 'Calibration')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, prior=PRIOR, context=DOC, control=CONTROL,
                orders=6)


def cube(q, x, keys, hit, slots, pos, bands, coeff, heads, f):
    answers = np.empty((8, len(keys), 9))
    for t in range(2):
        weight = torch.tensor(heads[t], dtype=torch.float32, device='cuda')
        doc = encode(x, pos, gate(f, weight, 'learned'), True)
        response = torch.tanh(f[0] @ weight).cpu().numpy()
        start = match(q, doc, keys)
        for a in range(2):
            for b in range(2):
                code = a + 2 * b + 4 * t
                out, _ = adjust(x, bands[a], coeff[b], pos, response, True)
                change = switches(hit, slots, bands[a], doc.data, out.data, len(keys))
                check(abs(match(q, out, keys) - start - change.sum(1)).max() < 1.e-11, 'Dot')
                answers[code] = change
                del out
        del doc
    return answers


def run(small):
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, _, control, old, q, d, loc, keys, pos, _, _, _, _, f = source()
    with chdir('../crossfit-v1120'):
        inner = receipt('fit')['scores']['inner']
    history = {}
    idx = d.copy()
    idx.data = np.arange(d.nnz)
    panels = dict(dual=db['dual'], agree=paired['agree'][0], ordinary=db['ordinary'])
    for i in ([1] if small else range(5)):
        take = check_split(db, keys, [i])
        sub = keys[take].copy()
        ids, sub[:, 1] = np.unique(sub[:, 1], return_inverse=True)
        x = d[ids]
        back = idx[ids].data
        check(np.array_equal(x.data, d.data[back]), 'Subset positions')
        hit = hits(q, x, sub)
        _, slots = design(hit, x, sub, np.zeros_like(x.indices))
        mass = hit[2].astype(float) * hit[3]
        outer = roles(d, loc, keys[~take, 1])[back] // 4
        base = np.asarray(control[str(i)]['collapsed']['coef'])
        vec = old['history'][str(i)]['learned']['coef']
        pair = {k: comparisons(v, take) for k, v in panels.items()}
        by = history[str(i)] = {}
        for j in range(5):
            if i == j:
                continue
            exclude = sorted((i, j))
            log = inner['-'.join(map(str, exclude))]
            check(log['excluded'] == exclude, 'Wrong inner fit')
            drop = check_split(db, keys, exclude)
            alt = roles(d, loc, keys[~drop, 1])[back] // 4
            coeff = [base, np.asarray(log['grid'])]
            heads = [vec, log['context']['coef']]
            v = cube(q, x, sub, hit, slots, pos[back], (outer, alt), coeff, heads, f)
            out = dict(migration=migration(outer, alt, slots, mass), keys=measure(v))
            for k, rows in pair.items():
                out[k] = measure(v[:, rows[:, 0]] - v[:, rows[:, 1]])
            by[str(j)] = out
        print(i, combine(list(by.values()))['dual'], flush=True)
    all_rows = [r for by in history.values() for r in by.values()]
    drop_zero = [by['0'] for i, by in history.items() if i != '0']
    keep_zero = [r for i, by in history.items() for j, r in by.items() if '0' not in (i, j)]
    return dict(history=history, pooled=combine(all_rows),
                drop=combine(drop_zero), keep=combine(keep_zero),
                targets={i: combine(list(by.values())) for i, by in history.items()})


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
