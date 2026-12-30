"""Independently cross-tabulate the L1.133 paired decisions by named arm."""

from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l127_router import match
from l149_role import predict
from l1116_run import source
from l1124_softcells import encode
from l1133_supply import EXTERNAL, INTERNAL, external, local

FIT = 'c9fa8d61a6a9ee90a18930f3319d55b40358a49931404f2b18d91b0f209fa49b'


def compare(rows, arms, scores, stats, prior):
    masks = []
    differences = []
    for key in arms:
        left, right = scores[key][rows].reshape(len(rows), -1, 2).transpose(2, 0, 1)
        check(np.isfinite(left + right).all(), 'Incomplete replay')
        win = np.all(left > right, axis=1)
        lose = np.all(left < right, axis=1)
        ref = stats['arms'][key]
        check(win.sum() == ref[0][0] and win.sum() - lose.sum() == ref[1][0], 'Wins or net')
        masks.append(win)
        differences.append(left - right)
    table = np.bincount(2 * masks[0].astype(int) + masks[1], minlength=4)
    switched = int(table[1] + table[2])
    rms = np.linalg.norm(differences[0] - differences[1]) / np.sqrt(differences[0].size)
    check(table.sum() == prior['n'] == len(rows), 'Denominator')
    check(switched == prior['switched'] and abs(rms - prior['rms']) < 1.e-12, 'Movement')
    return dict(order=list(arms), counts=table.tolist(), rms=float(rms))


def main():
    path = OUT / 'replay.json'
    check(not path.exists() and digest(OUT / 'fit.json') == FIT, 'Fit lock')
    old = receipt('fit')['scores']
    idle()
    torch.use_deterministic_algorithms(True)
    db, paired, by, _, context, q, d, _, keys, pos, row, doc, term, role, f = source()
    fixed = external()
    scores = {key: np.full(len(keys), np.nan) for key in EXTERNAL + INTERNAL}
    for fold, data in old['history'].items():
        take = db['block'] == int(fold)
        ix = np.unique(keys[take, 1])
        index = np.repeat(np.arange(d.shape[0]), np.diff(d.indptr))
        loc = pos[np.isin(index, ix)]
        sub = keys[take].copy()
        sub[:, 1] = np.searchsorted(ix, sub[:, 1])
        weight = np.asarray(by[fold]['learned']['weights'])
        lexical = predict(len(keys), row, doc, term, role, weight)[take]
        vec = context['history'][fold]['learned']['coef']
        w = torch.tensor(vec, dtype=torch.float32, device='cuda')
        response = torch.tanh(f[0] @ w).cpu().numpy()
        refs = {**fixed, **local(d, keys, take, int(fold))}
        for key, (ref, info) in refs.items():
            check(info == data['models'][key]['reference'], 'Reference')
            coef = np.asarray(data['models'][key]['coef'])
            _, y, _ = encode(d[ix], ref, coef, loc, response, 'both')
            scores[key][take] = lexical + match(q, y, sub)
    report = {}
    for scope in ('all', 'outside'):
        tables = old['tables' if scope == 'all' else scope]
        pairs = {'ordinary': db['ordinary'], 'dual': db['dual'], 'agree': paired['agree'][0]}
        report[scope] = {}
        for name, rows in pairs.items():
            if scope == 'outside':
                rows = rows[np.all(db['block'][rows] != 0, axis=1)]
            prior = old['drift'][scope][name]
            result = {}
            for kind, arms in [('external', EXTERNAL), ('internal', INTERNAL)]:
                result[kind] = compare(rows, arms, scores, tables[name], prior[kind])
                print(scope, name, kind, result[kind]['counts'], flush=True)
            report[scope][name] = result
    bind(path, dict(fit=FIT, code=digest(Path(__file__)), tables=report))


if __name__ == '__main__':
    main()
