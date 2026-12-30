"""Predict query-only transfers from relative angular neighborhoods."""

from hashlib import shake_256

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1246_intervene import lists
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, blocks, design, hybrid, rank
from l1274_setrank import LIMIT, TOL, objective, pack

WIDTHS = (6, 6, 1, 6)
COLUMNS = ('bands', 'scramble', 'mean', 'uniform')
ARMS = (*COLUMNS, 'set', 'raw', 'reflect', 'base', 'reverse')
SIZES = 2 ** np.arange(6)


def permutation(ids):
    key = np.sort(ids).astype('<i4').tobytes()
    seq = np.frombuffer(shake_256(key).digest(63 * 4), dtype='<u4')
    return seq.argsort(kind='stable')


def pool(z):
    return np.add.reduceat(z, SIZES - 1, axis=2) / np.sqrt(SIZES)


def angular(ids, w, v):
    """Produce four independent-encoding designs, no cross-query statistics."""
    sim = v @ v.transpose(0, 2, 1)
    labels = np.broadcast_to(ids[:, None, :], sim.shape)
    slots = np.arange(64)
    sim[:, slots, slots] = -np.inf
    order = np.lexsort((labels, -sim), axis=2)[:, :, :63]
    c = np.take_along_axis(sim, order, axis=2)
    mass = np.take_along_axis(w[:, None, :], order, axis=2)
    z = c * mass / mass.sum(2, keepdims=True)
    shuffled = np.stack([permutation(q) for q in ids])
    controls = np.take_along_axis(z, shuffled[:, None, :], axis=2)
    views = pool(z), pool(controls), z.sum(2, keepdims=True), pool(c / 63.)
    return tuple(x - x.mean(1, keepdims=True) for x in views)


def features(rows, mix, bank):
    ids, w = rows['qi'], rows['qw'].astype(float)
    lex, scale, _ = mix
    docs = iter(lists(rows))
    groups = {}
    start = 0
    for ix, v, _ in blocks(ids, w, bank):
        joined = np.concatenate(angular(ids[ix], w[ix], v), axis=2)
        for i, f in enumerate(joined, ix.start):
            d, g = next(docs)
            end = start + len(g)
            mask = g == 3
            if 0 < mask.sum() < len(g):
                a = d @ f
                base = (d @ w[i])[:, None] + lex[start:end] * scale.mean(0)
                groups.setdefault(len(g), []).append((a - a.mean(0), base - base.mean(0), mask))
            start = end
    check(start == len(lex) and len(groups), 'Feature alignment')
    return [tuple(np.stack(z) for z in zip(*group, strict=True)) for group in groups.values()]


def learn(rows, mix, bank, reference):
    groups = features(rows, mix, bank)
    params = np.zeros((len(reference), 5))
    params[:, 4] = reference
    info = {}
    start = 0
    for t, (name, width) in enumerate(zip(COLUMNS, WIDTHS, strict=True)):
        part = slice(start, start + width)
        start = part.stop
        data = [(x[:, :, part], s, mask, mask) for x, s, mask in groups]
        x, batch, norm, temp, total = pack(data)
        args = x, batch, 'set', total
        zero = np.zeros(width)
        initial = objective(zero, *args)[0]
        result = minimize(objective, zero, args=args, method='L-BFGS-B', jac=True,
                          options=dict(maxiter=LIMIT, ftol=1.e-13, gtol=1.e-8))
        gap = .5 * width * result.jac @ result.jac
        gain = initial - result.fun
        check(np.isfinite(result.fun) and gain > 0., 'No improvement')
        params[:width, t] = result.x * (temp / norm)
        info[name] = dict(steps=int(result.nit), start=float(initial), final=float(result.fun),
                          norm=float(norm), bound=float(gap), certified=bool(gap <= gain * TOL))
    return params, dict(fits=info, usable=total, temp=float(temp))


def predict(ids, w, bank, params):
    out = np.empty((len(ids), 5, 64))
    for ix, v, u in blocks(ids, w, bank):
        for j, x in enumerate(angular(ids[ix], w[ix], v)):
            out[ix, j] = np.einsum('qij,j->qi', x, params[:x.shape[2], j])
        out[ix, 4] = np.einsum('qij,j->qi', design(v, u, 'coord'), params[:, 4])
    return out


def encode(ids, weights, bank, params):
    w = weights.astype(float)
    out = predict(ids, w, bank, params)
    check(np.array_equal(out[:1], predict(ids[:1], w[:1], bank, params)), 'Singleton')
    binned = np.rint(out * 2 ** 32)
    fixed = np.ptp(binned, axis=2) == 0.
    levels = [*np.where(fixed[:, :, None], w[:, None], binned).transpose(1, 0, 2), w]
    moves = {k: grid(ids, w, f[:, :, None])(np.ones(1)) for k, f in zip(ARMS[:6], levels, strict=True)}
    moves.update(reflect=-moves['raw'], base=np.zeros_like(w), reverse=-moves['bands'])
    for k, delta in moves.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Positive FP16')
        check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Capacity')
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(moves['raw']).sum(1)), 'Equal cost')
    return moves, out


def training(rows, mix, bank, params):
    moves, _ = encode(rows['qi'], rows['qw'], bank, params)
    _, _, steps = rank(rows, dict(zip(SLOTS, moves.values(), strict=True)))
    delta = hybrid(rows, steps, mix).mean(0).transpose(1, 0, 2)
    return {k: v.reshape(-1).tolist() for k, v in zip(ARMS, delta, strict=True)}


def evaluate(data, probes, mixture, bank, params):
    moves, signals = encode(data['qi'], data['qw'], bank, params)
    control, probe = encode(probes['qi'], probes['qw'], bank, params)
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(data, {k: moves[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    diff = hybrid(data, steps, mixture)
    summary = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    stats, saved = score(probes, control)
    for t, k in enumerate(ARMS):
        learned[k].update({key: stats[k][key] for key in FIELDS[2:5]})
        learned[k].update(dict(zip(FIELDS[5:], summary[t].tolist(), strict=True)))
    margins = np.stack([saved['margin_' + k] for k in ('bands', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['bands'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['bands']
    gate = {f: all(main[f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in (*FIELDS[2:4], *FIELDS[5:])}
    gate['private'] = main['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    gate['pure'] = all(main[f] >= learned['base'][f] for f in FIELDS[:2])
    tests = []
    for cell in diff.transpose(1, 0, 2, 3):
        fair = .5 * (cell[:, :1] + cell[:, -1:])
        tests.append(screen(cell[:, :1] - np.concatenate([cell[:, 1:], fair], axis=1)))
    gate['screen'] = all(t['passed'] for t in tests)
    return learned, gate, tests, dict(signals=signals, probe=probe, steps=steps, values=values, diff=diff, **saved)
