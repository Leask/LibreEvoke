"""Upper bounds for independent stop decisions on archived actions."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1241_edgefit import ARMS

FLOOR = 5
BANK = ('raw', 'smooth', 'hard', 'native', 'donor', 'heaviest')
MENUS = dict(stop=BANK[:2], bank=BANK, first=('base', 'raw'),
             direct=('base', 'smooth'), both=('base', *BANK[:2]), any=('base', *BANK))


def counts(m):
    main = m[:, 0].reshape(-1, 2)
    w = (main > 0.).all(1)
    bad = (main < 0.).all(1)
    other = int((m[:, 1:] > 0.).sum())
    return dict(w=int(w.sum()), l=int(bad.sum()), p=int(w.sum() - bad.sum()), private=other)


def decide(m, protect):
    rights = m[:, :, 1:] > 0.
    legal = (~rights[:, :1] | rights).all(2) if protect else np.ones(m.shape[:2], dtype=bool)
    # Lexicographic order: shared sign, private wins, earliest option.
    objective = 3 * np.sign(m[:, :, 0]) + rights.sum(2)
    which = np.argmax(np.where(legal, objective, -np.inf), axis=1)
    selected = m[np.arange(len(m)), which]
    start = m[:, 0]
    check((np.sign(selected[:, 0]) >= np.sign(start[:, 0])).all(), 'Shared sign')
    if protect:
        check(((start[:, 1:] <= 0.) | (selected[:, 1:] > 0.)).all(), 'Private')
    initial, final = counts(start), counts(selected)
    final.update(repair=final['w'] - initial['w'], rescue=initial['l'] - final['l'])
    return final, which


def fair(m):
    check(m.shape[1:] == (2, 3), 'Binary menu')
    high = (m[:, :, 0] > 0.).mean(1).reshape(-1, 2).prod(1).sum()
    low = (m[:, :, 0] < 0.).mean(1).reshape(-1, 2).prod(1).sum()
    return dict(w=float(high), p=float(high - low), private=float((m[:, :, 1:] > 0.).sum() / 2.))


def evaluate(data, archive):
    w, _, other, main = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = np.concatenate([(main * y)[:, None, :], other * data['labels'][:, :, None]], axis=1)
    n = len(w) // 2
    rows, saved = {}, {}
    for k in ARMS:
        step = archive['step_' + k][:n].reshape(-1, 64)
        m = ((w + step)[:, None, :] * gap).sum(2)
        check(np.array_equal(m[:, 0], archive['margin_' + k][:n].ravel()), 'Shared drift')
        rows[k] = m
        saved['scores_' + k] = m.reshape(n, 2, 3)
    report = {}
    for label, keys in MENUS.items():
        m = np.stack([rows[k] for k in keys], axis=1)
        info = {}
        if len(keys) == 2:
            info['fair'] = fair(m)
        for mode in ('free', 'protected'):
            info[mode], choice = decide(m, mode == 'protected')
            saved[label + '_' + mode] = choice.reshape(n, 2).astype(float)
        report[label] = info
    actual = {k: counts(v) for k, v in rows.items()}
    return dict(menus=report, actual=actual), saved


def gate(report, matched):
    menus, actual = report['menus'], report['actual']
    best = menus['stop']['protected']
    refs = list(actual.values())
    ranks = best['w'] > max([r['w'] for r in refs] + [matched['wins']])
    ranks &= best['p'] > max([r['p'] for r in refs] + [matched['net']])
    retain = best['private'] >= max(actual[k]['private'] for k in ('base', 'raw'))
    return dict(stop=best['repair'] >= FLOOR and ranks and retain,
                bank=menus['bank']['free']['repair'] >= FLOOR,
                first=menus['first']['protected']['repair'] >= FLOOR)
