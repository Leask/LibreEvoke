"""Independent query selection of signed actions by first and second moments."""

from hashlib import shake_256

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1246_intervene import H, lists, metrics
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, hybrid, rank
from l1276_jointfloor import basis
from l1287_pickmotion import EPS, contrasts, options

SEED = 128801
RIDGE = .01
POLICIES = ('power', 'signed', 'native_pick', 'shuffle', 'native')
ARMS = (*POLICIES, 'raw', 'reflect', 'base', 'reverse')


def menu(ids, w):
    order = ids.argsort()
    key = ids[order].astype('<i4').tobytes()
    bits = np.frombuffer(shake_256(key).digest(8192), dtype='<u2').reshape(64, 64)
    col = bits[0].argsort(kind='stable')
    priority = H[:, col].astype(np.int32) * 65536 + bits[1:]
    levels = priority[:, order.argsort(), None]
    shape = levels.shape[:2]
    alloc = grid(np.broadcast_to(ids, shape), np.broadcast_to(w, shape), levels)
    step = alloc(np.ones(1))
    check((abs(step) <= .25 * w).all() and abs(step[0]).sum() > 0., 'Budget')
    for after in (w + step, w - step):
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    return step


def actions(rows):
    return np.stack([menu(ids, w.astype(float)) for ids, w in zip(rows['qi'], rows['qw'], strict=True)])


def validate_teacher(data, delta, axes, old):
    values, stats = [], []
    for r, (docs, grade) in enumerate(lists(data)):
        w = data['qw'][r].astype(float)
        check((abs(delta[r]).sum(1) == abs(data['step'][r]).sum()).all(), 'Equal budget')
        s = docs @ np.vstack([w + delta[r], w - delta[r]]).T
        obs = [metrics(s[i::2], grade[i::2]) for i in (0, 1)]
        for side in (0, 1):
            probs, counts = options(delta[r] @ axes[r, side].T)
            choice = probs @ np.column_stack([obs[side], obs[1 - side]])
            values.append(np.vstack([choice, old[r, side, [9, 10, 0, 11]]]))
            stats.append(counts)
    values = np.stack(values).reshape(len(delta), 2, -1, 4)
    return dict(counts=np.sum(stats, axis=0).tolist(), **contrasts(values)), values


def design(ids, weights, bank, delta):
    w = weights.astype(float)
    x = np.concatenate([basis(ids, w, bank), w[:, :, None]], axis=-1)
    x -= x.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.square(x).mean(1, keepdims=True))
    x /= np.where(scale > EPS, scale, 1.)
    mass = .5 * np.abs(delta[:, 0]).sum(1)
    return np.einsum('qki,qij->qkj', delta, x) / mass[:, None, None]


def lift(z):
    f = (z[..., :, None] * z[..., None, :]).reshape(*z.shape[:2], -1)
    return f - f.mean(1, keepdims=True)


def responses(delta, axes):
    # [query, family half, supervision, motion]
    raw = np.einsum('qki,qhti->qhtk', delta, axes)
    rms = np.sqrt(np.square(raw).mean(-1, keepdims=True))
    return raw / np.where(rms > EPS, rms, 1.), rms[..., 0] > EPS


def solve(x, y, active):
    # Sum the half-targets; the design is identical for both halves.
    check(active.any(), 'No supervision')
    count = active.sum() * x.shape[1]
    gram = np.einsum('qki,qkj,q->ij', x, x, active.sum(1), optimize=True) / count
    rhs = np.einsum('qki,qk->i', x, (y * active[:, :, None]).sum(1)) / count
    lhs = gram + RIDGE * np.eye(len(gram))
    coef = np.linalg.solve(lhs, rhs)
    check(np.max(np.abs(lhs @ coef - rhs)) < 1.e-9, 'Ridge optimum')
    return coef


def learn(z, response, active, site):
    square = lift(z)
    rng = np.random.default_rng(SEED + site)
    perm = rng.permuted(np.tile(np.arange(z.shape[1]), (len(z), 1)), axis=1)
    signed, power = [], []
    for j in (0, 1):
        y, ok = response[:, :, j], active[:, :, j]
        signed.append(solve(z, y, ok))
        power.append(solve(square, y * y - 1., ok))
    null = np.take_along_axis(response[:, :, 0], perm[:, None], axis=2)
    power.append(solve(square, null * null - 1., active[:, :, 0]))
    return dict(signed=np.column_stack(signed), power=np.column_stack(power),
                perm=perm.astype(np.int32))


def select(z, params):
    s = np.einsum('qki,ij->qkj', z, params['signed'])
    p = np.einsum('qki,ij->qkj', lift(z), params['power'])
    options = np.stack([p[:, :, 0], abs(s[:, :, 0]), p[:, :, 1],
                        p[:, :, 2], p[:, :, 1]], axis=1)
    chosen = options.argmax(2)
    signed = s[np.arange(len(s))[:, None], chosen, [0, 0, 0, 0, 1]]
    return (np.where(signed >= 0., 1, -1) * (chosen + 1)).astype(np.int32)


def capture(choice, response, active):
    y = response[:, :, 0]
    z = np.take_along_axis(y, abs(choice[:, None, :]) - 1, axis=2) * np.sign(choice[:, None, :])
    kept = z[active[:, :, 0]]
    check(len(kept), 'Empty diagnostic')
    return dict(halves=len(kept), energy=np.square(kept).mean(0).tolist(),
                signed=kept.mean(0).tolist())


def policy(rows, bank, delta, z, params):
    ids, w = rows['qi'], rows['qw'].astype(float)
    pick = select(z, params)
    single = menu(ids[0], w[0])[None]
    check(np.array_equal(single[0], delta[0]), 'Single menu')
    solo = design(ids[:1], w[:1], bank, single)
    check(np.array_equal(pick[:1], select(solo, params)), 'Single action')
    take = delta[np.arange(len(delta))[:, None], abs(pick) - 1] * np.sign(pick[:, :, None])
    out = dict(zip(POLICIES, take.transpose(1, 0, 2), strict=True))
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    check((np.abs(take).sum(2) == abs(raw).sum(1)[:, None]).all(), 'Cost')
    out.update(raw=raw, reflect=-raw, base=np.zeros_like(raw), reverse=-out['power'])
    return out, pick


def evaluate(data, probes, mixture, bank, delta, z, params):
    moves, signals = policy(data, bank, delta, z, params)
    other = actions(probes)
    x = design(probes['qi'], probes['qw'], bank, other)
    control, probe = policy(probes, bank, other, x, params)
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
