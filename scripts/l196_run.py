"""Freeze the title-wide lexical factor and separate mean from identity."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import LEX
from l164_run import panel
from l168_gate import gate
from l171_refit import audit
from l195_run import states
from l195_wordgate import fold_input, setup
from l196_scaleaudit import ARMS, REPEATS, SEED, panel_table, permutations

PARENT = 'f0927bc829857e7887fe21a3135cf6305cec9f2e119b2ff5263c4555c5426000'
CONTROL = '117b72a7cda0e68349c6f3ebcb1dd00a7bd5f94cbcd2097f94ae9ce21b9097e9'


def config():
    files = ['l1-96-scaleaudit.md', 'l196_scaleaudit.py', 'l196_run.py', 'test_l196.py']
    check(digest(Path('../wordgate-v195/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../wordstate-v194/results/fit.json')) == CONTROL, 'Control')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, control=CONTROL, lexical=LEX, seed=SEED, repeats=REPEATS)


def run(small):
    idle()
    db = prepare()
    _, paired, by = panel(db)
    with chdir('../wordgate-v195'):
        ref = receipt('smoke' if small else 'fit')['scores']
    d, h, count, role, row, slot, term, owner = states(db)
    sizes = np.diff(d.indptr)
    check((count > 0).all(), 'Unaligned title')
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    pos, owners, design = setup(d, count, h, 'cuda')
    del h
    n = len(db['ids'])
    scores = {k: np.full(n, np.nan) for k in ARMS}
    perms = {k: np.full((REPEATS, n), np.nan) for k in ('any', 'length')}
    history = {}
    for fold in ([1] if small else np.unique(db['block'])):
        held = db['block'] == fold
        test = np.isin(np.unique(db['ids']), db['ids'][held])
        check(not np.intersect1d(db['ids'][held], db['ids'][~held]).size, 'Item overlap')
        old = ref['history'][str(fold)]
        w = np.asarray(by[str(fold)]['learned']['weights'])
        values = (d.data.astype(float) * w[role].mean(1)).astype('f')
        f = fold_input(design, values, pos >= 0, owners)
        head = torch.tensor(old['prior']['coef'], dtype=torch.float32, device='cuda')
        move = gate(f, head, 'prior').cpu().numpy().astype(float)[pos]
        delta = np.zeros(len(sizes))
        delta[owner] = move
        check(np.array_equal(move, delta[owner]), 'Not an item scalar')
        mean = delta[~test & (sizes > 0)].mean()
        test &= sizes > 0
        v = delta[test]
        sub = held[row]
        r, idx, q = row[sub], slot[sub], term[sub]
        key = np.searchsorted(np.flatnonzero(test), owner[idx])
        base = values[idx].astype(float)

        def apply(scale):
            changed = (base * (1. + scale[key])).astype('f')
            check((changed > 0.).all(), 'Nonpositive')
            return db['sem'][held] + np.bincount(r, q * changed, minlength=n)[held]

        for k, z in zip(ARMS, (np.zeros_like(v), np.full_like(v, mean), v - mean, v), strict=True):
            scores[k][held] = apply(z)
        for j, (a, b) in enumerate(permutations(v, sizes[test], SEED + 100 * int(fold))):
            perms['any'][j, held] = apply(a)
            perms['length'][j, held] = apply(b)
        counts = audit(db, paired, scores, held)
        for k in counts:
            for name in ('lexical', 'prior'):
                check(counts[k][name] == old['counts'][k][name], 'Frozen replay')
        history[str(fold)] = dict(counts=counts, mean=float(mean), held_mean=float(v.mean()),
                                  std=float(v.std()), n=len(v))
    report = {}
    for tag, ix in [('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]:
        blocks = db['block'][ix[:, 0]]
        masks = dict(all=blocks == 1 if small else np.ones(len(ix), bool))
        if not small:
            masks['outside'] = blocks != 0
        report[tag] = {}
        for k, keep in masks.items():
            x = ix[keep]
            report[tag][k] = panel_table(x, db['group'][x[:, 0]], scores, perms)
        print(tag, report[tag]['all']['shares'])
    return dict(history=history, tables=report, peak=torch.cuda.max_memory_allocated())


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
