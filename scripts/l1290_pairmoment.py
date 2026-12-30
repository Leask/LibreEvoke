"""Separate reproducible projections from disagreement between two product panels."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, hybrid, rank
from l1289_slotmoment import RIDGE, STEPS, design, fit, normalize, refine

BOOT = 129001
SEED = 129011
POLICIES = ('power', 'signed', 'native_pick', 'shuffle', 'within')
ARMS = (*POLICIES, 'raw', 'reflect', 'base', 'reverse')


def decompose(steps, axes):
    y, ok = normalize(axes, -1)
    keep = ok.all(axis=(1, 2))
    check(keep.any(), 'Missing paired votes')
    mass = abs(steps).sum(-1)
    check((mass > 0.).all(), 'Nonzero cost')
    response = np.einsum('qki,qhi->qhk', steps, y[:, :, 0]) / mass[:, None]
    p, q = response[keep].transpose(1, 0, 2)
    within = (p * p + q * q) / 2.
    common = p * q
    dispersion = .5 * np.square(p - q)
    check(abs(within - common - dispersion).max() < 1.e-10, 'Energy identity')
    return np.stack([within, common, dispersion], axis=-1), response[ok[:, :, 0]]


def account(steps, axes, site, controls):
    matched, single = decompose(steps, axes)
    delta = matched[:, :1] - matched[:, controls]
    n = len(delta)
    rng = np.random.default_rng(BOOT + site)
    counts = rng.multinomial(n, np.full(n, 1. / n), size=2000)
    draws = counts @ delta.reshape(n, -1) / n
    interval = np.quantile(draws, [.05, .95], axis=0).reshape(2, len(controls), 3)
    return dict(n=n, halves=len(single), energy=np.square(single).mean(0).tolist(),
                means=matched.mean(0).tolist(), delta=delta.mean(0).tolist(),
                interval=interval.tolist())


def cross(x, y, signs):
    n, m, d = x.shape
    g = x.transpose(0, 2, 1) @ x / m
    lhs = np.einsum('qij,qkl->ikjl', g, g, optimize=True).reshape(d * d, -1) / n
    u = np.einsum('qij,qhi->hqj', x, y) / m
    half = (u[0] * signs[:, None]).T @ u[1] / n
    rhs = .5 * (half + half.T)
    raw = np.linalg.solve(lhs + RIDGE * np.eye(d * d), rhs.ravel()).reshape(d, d)
    check(abs((g @ raw @ g).mean(0) + RIDGE * raw - rhs).max() < 1.e-9, 'Cross equations')
    eig, v = np.linalg.eigh(.5 * (raw + raw.T))
    return (v * eig.clip(min=0.)) @ v.T, eig


def learn(z, axes, site):
    y, ok = normalize(axes, -1)
    keep = ok.all(axis=(1, 2))
    check(keep.any(), 'Missing paired votes')
    x = z[keep]
    human, native = y[keep].transpose(2, 0, 1, 3)
    signed, within, base = fit(x, human, ok[keep, :, 0])
    rng = np.random.default_rng(SEED + site)
    signs = rng.choice([-1., 1.], len(x))
    unit = np.ones(len(x))
    h = cross(x, human, unit)
    b = cross(x, native, unit)
    noise = cross(x, human, signs)
    power, spectrum = map(np.stack, zip(h, b, noise, (within, base), strict=True))
    return dict(signed=signed, power=power, spectrum=spectrum, keep=keep, signs=signs)


def policy(rows, x, params):
    ids, w = rows['qi'], rows['qw'].astype(float)
    h = np.einsum('qij,j->qi', x, params['signed'])
    a, c, shuffle, within = params['power']
    rank_one = np.outer(params['signed'], params['signed'])
    arms = [(h, m) for m in (a, rank_one, c, shuffle, within)]
    out, trace = {}, []
    for k, (v, m) in zip(POLICIES, arms, strict=True):
        out[k], passed = refine(ids, w, x, v, m)
        trace.append(passed)
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    out.update(raw=raw, reflect=-raw, base=np.zeros_like(raw), reverse=-out['power'])
    for k, delta in out.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        check(not delta.sum(1).any() and (abs(delta) <= .25 * w).all(), 'Cap')
        if k != 'base':
            check((abs(delta).sum(1) == abs(raw).sum(1)).all(), 'Cost')
    check(not trace[1].any(), 'Rank-one linear optimum')
    return out, np.stack(trace, axis=1)


def evaluate(data, probes, mixture, bank, x, params):
    moves, signals = policy(data, x, params)
    other = design(probes, bank)
    control, probe = policy(probes, other, params)
    for rows, original in ((data, moves), (probes, control)):
        one = {k: rows[k][:1] for k in ('qi', 'qw')}
        solo = policy(one, design(one, bank), params)[0]
        check(all(np.array_equal(solo[k], v[:1]) for k, v in original.items()), 'Singleton')
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(data, {k: moves[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    diff = hybrid(data, steps, mixture)
    summary = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    stats, saved = score(probes, control)
    for t, k in enumerate(ARMS):
        learned[k].update({key: stats[k][key] for key in FIELDS[2:5]})
        learned[k].update(dict(zip(FIELDS[5:], summary[t].tolist(), strict=True)))
    margins = np.stack([saved['margin_' + k] for k in ('power', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['power'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['power']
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
