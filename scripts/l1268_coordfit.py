"""Fit coordinate-level atom interactions without a document-dependent query."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score, transfer
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1249_credit import MID, PILOT
from l1251_farvote import screen
from l1258_atomridge import ARMS as SLOTS, rank

FITS = ('coord', 'rolled', 'square', 'cosine', 'native_far')
ARMS = (*FITS, 'raw', 'reflect', 'base', 'reverse')
FIELDS = ('pair', 'head', 'wins', 'net', 'private', 'word_pair', 'word_head', 'gram_pair', 'gram_head')


def blocks(ids, weights, bank):
    check(ids.shape == weights.shape and ids.shape[1] == 64, 'Q64')
    check((weights > 0.).all() and (ids >= 0).all(), 'Support')
    for start in range(0, len(ids), 64):
        ix = slice(start, start + 64)
        v = bank[ids[ix]]
        w = weights[ix, :, None].astype(float)
        z = w * v
        u = (z.sum(1, keepdims=True) - z) / (w.sum(1, keepdims=True) - w)
        yield ix, v, u


def design(v, u, name):
    if name == 'rolled':
        x = v * np.roll(u, u.shape[-1] // 2, axis=2)
    elif name == 'square':
        x = v * v
    else:
        x = v * u
    return x - x.mean(1, keepdims=True)


def fit(ids, weights, bank, target):
    width = bank.shape[1]
    check(target.shape == (*ids.shape, 2), 'H and B')
    normal = np.zeros((3, width, width))
    rhs = np.zeros((width, len(FITS)))
    for ix, v, u in blocks(ids, weights, bank):
        y = target[ix].reshape(-1, 2)
        for t, key in enumerate(FITS[:3]):
            x = design(v, u, key).reshape(-1, width)
            normal[t] += x.T @ x
            rhs[:, t] += x.T @ y[:, 0]
            if t == 0:
                rhs[:, 4] += x.T @ y[:, 1]
    params = np.zeros_like(rhs)
    for j, g in enumerate(normal):
        cols = [0, 4] if j == 0 else [j]
        ridge = g.trace() / width
        check(ridge > 0., 'Zero geometry')
        params[:, cols] = np.linalg.solve(g + ridge * np.eye(width), rhs[:, cols])
    # Cosine is the sum of all aligned coordinates; trace/width uses width one here.
    params[:, 3] = rhs[:, 0].sum() / (2. * normal[0].sum())
    check(np.isfinite(params).all(), 'Parameters')
    return params


def predict(ids, weights, bank, params):
    out = np.empty((len(ids), len(FITS), 64))
    for ix, v, u in blocks(ids, weights, bank):
        for j, name in enumerate(FITS[:3]):
            x = design(v, u, name)
            cols = [0, 3, 4] if j == 0 else [j]
            for col in cols:
                out[ix, col] = np.einsum('qij,j->qi', x, params[:, col])
    return out


def encode(ids, weights, bank, params):
    w = weights.astype(float)
    out = predict(ids, w, bank, params)
    check(np.array_equal(out[:1], predict(ids[:1], w[:1], bank, params)), 'Single query')
    limits = np.rint(out * 2 ** 32)
    moves = {}
    for i, k in enumerate((*FITS, 'raw')):
        level = limits[:, i] if k != 'raw' else w
        moves[k] = grid(ids, w, level[:, :, None])(np.ones(1))
        check(np.array_equal(moves[k][0], transfer(ids[0], w[0], level[0])[0]), 'Allocator')
    moves.update(reflect=-moves['raw'], base=np.zeros_like(w), reverse=-moves['coord'])
    for k, delta in moves.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Positive FP16')
        check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Capacity')
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(moves['raw']).sum(1)), 'Equal cost')
    return moves, out


def hybrid(data, steps, mixture):
    lex, scale, previous = mixture
    held = np.zeros((len(steps), 2, 2, len(ARMS), 2))
    start = 0
    for r, (docs, g) in enumerate(lists(data)):
        sem = docs @ (data['qw'][r].astype(float) + steps[r]).T
        end = start + len(g)
        for side in range(2):
            ix = slice(1 - side, None, 2)
            for k in range(2):
                z = sem[ix] + lex[start:end][ix, k, None] * scale[side, k]
                held[r, side, k] = metrics(z, g[ix])
        start = end
    check(start == len(lex), 'Lexical rows')
    check(np.allclose(held[:, :, :, [7, 5]], previous[:, :, :, [1, 2]], rtol=0., atol=1.e-12), 'Hybrid replay')
    return (held - held[:, :, :, 7:8]).mean(1)


def assess(data, probes, bank, params, mixture):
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
    margins = np.stack([saved['margin_' + k] for k in ('coord', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['coord'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['coord']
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
