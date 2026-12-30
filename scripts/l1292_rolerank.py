"""Query-only residual features from the frozen prefix/mask experiment."""

from hashlib import shake_256

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, hybrid, rank
from l1289_slotmoment import RIDGE, design, fit, normalize

POLICIES = ('dd', 'signed', 'qd', 'dq', 'permuted')
ARMS = (*POLICIES, 'raw', 'reflect', 'base', 'reverse')


def permute(ids, values):
    order = np.argsort(ids, axis=1)
    result = np.empty_like(values)
    for q, index in enumerate(order):
        key = ids[q, index].astype('<i4').tobytes()
        draw = np.frombuffer(shake_256(key).digest(512), dtype='<u8')
        result[q, index] = values[q, index[draw.argsort(kind='stable')]]
    return result


def extra(ids, views, residual):
    y = views[:, [3, 1, 2]].transpose(0, 2, 1).astype(float)
    rms = np.sqrt(np.square(y - y.mean(1, keepdims=True)).mean(1, keepdims=True))
    z = np.divide(residual, rms, out=np.zeros_like(residual), where=rms > 0.)
    placebo = permute(ids, z[:, :, 0])
    return np.concatenate([z, placebo[:, :, None]], axis=2)


def learn(x, z, human):
    y, ok = normalize(human, -1)
    b = fit(x, y, ok)[0]
    residual = y - (x @ b)[:, None]
    num = np.einsum('qhi,qij->qhj', residual, z)[ok].mean(0) / 64.
    den = np.average(np.square(z).mean(1), axis=0, weights=ok.sum(1))
    coeff = num / (den + RIDGE)
    check(abs(x.transpose(0, 2, 1) @ z[:, :, :3]).max() < 1.e-7, 'Orthogonality')
    check(np.isfinite(coeff).all(), 'Finite response')
    return dict(signed=b, coeff=coeff)


def policy(rows, x, z, params):
    ids, w = rows['qi'], rows['qw'].astype(float)
    linear = np.einsum('qij,j->qi', x, params['signed'])
    extra_score = z * params['coeff']
    signals = np.stack([linear + extra_score[:, :, 0], linear,
                        *(linear + extra_score[:, :, j] for j in range(1, 4))], axis=1)
    out = {k: grid(ids, w, v[:, :, None])(np.ones(1))
           for k, v in zip(POLICIES, signals.transpose(1, 0, 2), strict=True)}
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    out.update(raw=raw, reflect=-raw, base=np.zeros_like(raw), reverse=-out['dd'])
    for k, delta in out.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        check(not delta.sum(1).any() and (abs(delta) <= .25 * w).all(), 'Cap')
        if k != 'base':
            check((abs(delta).sum(1) == abs(raw).sum(1)).all(), 'Cost')
    return out, signals


def evaluate(data, probes, mixture, bank, z, other, params):
    def checked(rows, z):
        steps, predicted = policy(rows, design(rows, bank), z, params)
        single = {k: rows[k][:1] for k in ('qi', 'qw')}
        solo = policy(single, design(single, bank), z[:1], params)[0]
        check(all(np.array_equal(solo[k], v[:1]) for k, v in steps.items()), 'Singleton')
        return steps, predicted

    moves, signals = checked(data, z)
    control, probe = checked(probes, other)
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(data, {k: moves[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    diff = hybrid(data, steps, mixture)
    summary = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    stats, saved = score(probes, control)
    for t, k in enumerate(ARMS):
        learned[k].update({key: stats[k][key] for key in FIELDS[2:5]})
        learned[k].update(dict(zip(FIELDS[5:], summary[t].tolist(), strict=True)))
    margins = np.stack([saved['margin_' + k] for k in ('dd', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['dd'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['dd']
    gate = {f: all(main[f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in (*FIELDS[2:4], *FIELDS[5:])}
    gate['private'] = main['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    gate['pure'] = all(main[f] >= learned['base'][f] for f in FIELDS[:2])
    tests = []
    for cell in diff.transpose(1, 0, 2, 3):
        fair = .5 * (cell[:, :1] + cell[:, -1:])
        tests.append(screen(cell[:, :1] - np.concatenate([cell[:, 1:], fair], axis=1)))
    gate['screen'] = all(t['passed'] for t in tests)
    transitions = dict(repairs=stats['dd']['repairs'], loss=stats['dd']['loss'],
                       changed=(steps[:, :1] != steps).any(-1).sum(0).tolist(),
                       pair=(values[:, :1, 0] != values[:, :, 0]).sum(0).tolist(),
                       head=(values[:, :1, 1] != values[:, :, 1]).sum(0).tolist())
    return learned, gate, tests, transitions, dict(signals=signals, probe=probe, steps=steps,
                                                 values=values, diff=diff, **saved)
